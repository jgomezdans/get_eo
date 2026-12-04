"""Other MODIS land products (burned area, albedo, BRDF, NBAR, LAI/FAPAR,
VI, LST, GPP, ET, land cover) from Earth Engine or NASA Earthdata.

Every product here is a sinusoidal-tile grid product, so they all go
through one reader: the AOI window of each granule is read (Earth Engine
``computePixels`` on the native grid, or the downloaded HDF4 tile from
LP DAAC), scaled to physical units, masked with the product's own QA and
optionally reprojected. A product is described by a :class:`Product` with
one :class:`Layer` per science dataset, so adding one is a table entry.

Output layout (``open_modis_product``)
--------------------------------------
* one variable per layer, (time, y, x), or (time, band, y, x) for
  per-band layers (MCD43 albedo/NBAR/BRDF parameters).
* value layers are float32 in physical units, NaN for fill, out of range
  or (with ``quality`` != 'all') failed QA.
* QA and class layers (land cover, QA bit fields) keep their stored
  integers, so they can be decoded further.
* ``time`` is the product's own date: the first day of the composite
  period (MCD15, MOD13, MOD16, MOD17, MCD64A1), the day of the 16-day
  window it is centred on (MCD43), the day (MOD11A1) or the year (MCD12Q1).
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field, replace

import dask
import dask.array as da
import numpy as np
import xarray as xr
from shapely.geometry.base import BaseGeometry

from get_eo._coarse import SINU, OutGrid, grid_footprint, target_grid, warp
from get_eo._coarse_qa import bits
from get_eo._grid import Bounds, aoi_bounds, aoi_mask
from get_eo._search import choose_tile

log = logging.getLogger(__name__)

RES_500 = 463.31271652777775
RES_1K = 2 * RES_500

QUALITY_LEVELS = ("best", "good", "all")


@dataclass(frozen=True)
class Layer:
    """One science dataset of a product.

    ``value = dn * scale + offset`` for DNs inside ``valid`` (inclusive);
    anything else is NaN. ``raw`` layers keep their integers. ``fill`` is
    the DN written where Earth Engine has the pixel masked.
    """
    hdf: str                      # SDS name in the HDF4 file
    gee: str                      # band name in Earth Engine
    dtype: str                    # stored type
    fill: int
    scale: float = 1.0
    offset: float = 0.0
    valid: tuple | None = None    # DN range kept
    raw: bool = False             # keep integers (QA, classes)
    qa: str | None = None         # key of the QA layer that masks this one
    hdf_band: int = 1             # band of a multi-band SDS (MCD43A1)
    units: str = ""
    group: str | None = None      # stack into (band, y, x) under this name
    band: str | None = None       # band label within ``group``


@dataclass(frozen=True)
class Product:
    name: str
    cmr: str                      # CMR STAC collection (LP DAAC cloud)
    gee: str                      # Earth Engine collection
    res: float
    layers: dict                  # key -> Layer
    default: tuple                # output variables returned by default
    period: str
    qa_bad: dict = field(default_factory=dict)   # qa key -> f(qa, level)
    description: str = ""
    # Earth Engine masks some valid codes (MCD64A1 'unburned'); gee_fix
    # restores the stored DNs from the masked pixels (set to GEE_MASKED)
    # and the layers in gee_needs, which are then always read.
    gee_fix: object = None
    gee_needs: tuple = ()

    def outputs(self) -> dict[str, list[str]]:
        """``{output variable: [layer keys]}``; a group is one variable."""
        out: dict[str, list[str]] = {}
        for k, la in self.layers.items():
            out.setdefault(la.group or k, []).append(k)
        return out


# ---------------------------------------------------------------------------
# QA decoders: True = reject at this quality level
# ---------------------------------------------------------------------------

def _modlai_bad(qc, level):
    """MOD15/MCD15 ``FparLai_QC`` (also MOD16 ``ET_QC``, MOD17 ``Psn_QC``):
    bits 5-7 SCF_QC, 0 = main algorithm, 1 = main algorithm saturated,
    2-3 = backup algorithm, 4 = not produced; bits 3-4 cloud state."""
    scf = bits(qc, 5, 3)
    if level == "best":
        return (scf != 0) | (bits(qc, 3, 2) != 0)
    return scf > 1


def _mcd43_bad(q, level):
    """MCD43 mandatory quality: 0 = full BRDF inversion, 1 = magnitude
    inversion (backup), 255 = fill."""
    return q != 0 if level == "best" else q > 1


def _mcd64_bad(qa, level):
    """MCD64A1 ``QA``: bit 0 land, bit 1 valid data, bit 2 mapping period
    shortened, bits 5-7 special condition (0 = none)."""
    bad = (bits(qa, 1, 1) == 0) | (bits(qa, 0, 1) == 0)
    if level == "best":
        bad |= (bits(qa, 2, 1) == 1) | (bits(qa, 5, 3) != 0)
    return bad


def _mod13_bad(rel, level):
    """MOD13 pixel reliability: 0 good, 1 marginal, 2 snow/ice, 3 cloudy."""
    return rel != 0 if level == "best" else (rel < 0) | (rel > 1)


def _mod11_bad(qc, level):
    """MOD11 ``QC_Day``/``QC_Night``: bits 0-1 mandatory QA (0 good,
    1 other quality, 2-3 not produced); bits 6-7 LST error (0 <= 1 K,
    1 <= 2 K, 2 <= 3 K, 3 > 3 K)."""
    m = bits(qc, 0, 2)
    if level == "best":
        return (m != 0) | (bits(qc, 6, 2) > 0)
    return (m > 1) | (bits(qc, 6, 2) > 1)


# ---------------------------------------------------------------------------
# Product table
# ---------------------------------------------------------------------------

def _qa8(hdf, gee=None, **kw):
    return Layer(hdf, gee or hdf, "uint8", 255, raw=True, **kw)


def _lai(sfx: str = "_500m") -> dict:
    return {
        "lai": Layer(f"Lai{sfx}", f"Lai{sfx}", "uint8", 255, 0.1,
                     valid=(0, 100), qa="fparlai_qc", units="m2 m-2"),
        "fpar": Layer(f"Fpar{sfx}", f"Fpar{sfx}", "uint8", 255, 0.01,
                      valid=(0, 100), qa="fparlai_qc", units="1"),
        "lai_sd": Layer(f"LaiStdDev{sfx}", "LaiStdDev" + sfx, "uint8", 255,
                        0.1, valid=(0, 100), qa="fparlai_qc", units="m2 m-2"),
        "fpar_sd": Layer(f"FparStdDev{sfx}", "FparStdDev" + sfx, "uint8",
                         255, 0.01, valid=(0, 100), qa="fparlai_qc",
                         units="1"),
        "fparlai_qc": _qa8("FparLai_QC"),
        "fparextra_qc": _qa8("FparExtra_QC"),
    }


def _mcd15a3h() -> dict:
    d = _lai()
    # Earth Engine drops the _500m suffix in MCD15A3H
    return {k: replace(v, gee=v.gee.replace("_500m", "")) for k, v in d.items()}


_MCD43_BANDS = [f"Band{i}" for i in range(1, 8)] + ["vis", "nir", "shortwave"]
_MCD43_LABEL = {**{f"Band{i}": f"b{i}" for i in range(1, 8)},
                "vis": "vis", "nir": "nir", "shortwave": "shortwave"}
MCD43_WL = {"b1": 645.0, "b2": 858.5, "b3": 469.0, "b4": 555.0,
            "b5": 1240.0, "b6": 1640.0, "b7": 2130.0}


def _mcd43_quality(bands) -> dict:
    return {f"quality_{_MCD43_LABEL[b]}": _qa8(
        f"BRDF_Albedo_Band_Mandatory_Quality_{b}", group="quality",
        band=_MCD43_LABEL[b]) for b in bands}


def _mcd43a3() -> dict:
    d = {}
    for kind in ("BSA", "WSA"):
        for b in _MCD43_BANDS:
            lab = _MCD43_LABEL[b]
            d[f"{kind.lower()}_{lab}"] = Layer(
                f"Albedo_{kind}_{b}", f"Albedo_{kind}_{b}", "int16", 32767,
                0.001, valid=(0, 32766), qa=f"quality_{lab}", units="1",
                group=kind.lower(), band=lab)
    return {**d, **_mcd43_quality(_MCD43_BANDS)}


def _mcd43a4() -> dict:
    d = {}
    for b in _MCD43_BANDS[:7]:
        lab = _MCD43_LABEL[b]
        d[f"nbar_{lab}"] = Layer(
            f"Nadir_Reflectance_{b}", f"Nadir_Reflectance_{b}", "int16",
            32767, 1e-4, valid=(0, 32766), qa=f"quality_{lab}", units="1",
            group="nbar", band=lab)
    return {**d, **_mcd43_quality(_MCD43_BANDS[:7])}


def _mcd43a1() -> dict:
    d = {}
    for b in _MCD43_BANDS:
        lab = _MCD43_LABEL[b]
        for i, k in enumerate(("iso", "vol", "geo")):
            d[f"{k}_{lab}"] = Layer(
                f"BRDF_Albedo_Parameters_{b}",
                f"BRDF_Albedo_Parameters_{b}_{k}", "int16", 32767, 0.001,
                valid=(0, 32766), qa=f"quality_{lab}", hdf_band=i + 1,
                units="1", group=k, band=lab)
    return {**d, **_mcd43_quality(_MCD43_BANDS)}


def _mod13() -> dict:
    p = "500m 16 days "

    def v(hdf, gee, fill, scale, lo, hi, units="1"):
        return Layer(p + hdf, gee, "int16", fill, scale, valid=(lo, hi),
                     qa="pixel_reliability", units=units)
    return {
        "ndvi": v("NDVI", "NDVI", -3000, 1e-4, -2000, 10000),
        "evi": v("EVI", "EVI", -3000, 1e-4, -2000, 10000),
        "red": v("red reflectance", "sur_refl_b01", -1000, 1e-4, 0, 10000),
        "nir": v("NIR reflectance", "sur_refl_b02", -1000, 1e-4, 0, 10000),
        "blue": v("blue reflectance", "sur_refl_b03", -1000, 1e-4, 0, 10000),
        "mir": v("MIR reflectance", "sur_refl_b07", -1000, 1e-4, 0, 10000),
        "vza": v("view zenith angle", "ViewZenith", -10000, 0.01, 0, 18000,
                 "deg"),
        "sza": v("sun zenith angle", "SolarZenith", -10000, 0.01, 0, 18000,
                 "deg"),
        "raa": v("relative azimuth angle", "RelativeAzimuth", -4000, 0.01,
                 -18000, 18000, "deg"),
        "composite_doy": Layer(p + "composite day of the year", "DayOfYear",
                               "int16", -1, valid=(1, 366), qa=None,
                               units="day of year"),
        "pixel_reliability": Layer(p + "pixel reliability", "SummaryQA",
                                   "int8", -1, raw=True),
        "vi_quality": Layer(p + "VI Quality", "DetailedQA", "uint16", 65535,
                            raw=True),
    }


def _mod11() -> dict:
    def lst(dn):
        return Layer(f"LST_{dn}_1km", f"LST_{dn}_1km", "uint16", 0, 0.02,
                     valid=(7500, 65535), qa=f"qc_{dn.lower()}", units="K")

    def vt(dn):
        return Layer(f"{dn}_view_time", f"{dn}_view_time", "uint8", 255, 0.1,
                     valid=(0, 240), qa=f"qc_{dn.lower()}",
                     units="h (local solar time)")

    def va(dn):
        return Layer(f"{dn}_view_angl", f"{dn}_view_angle", "uint8", 255, 1.0,
                     -65.0, valid=(0, 130), qa=f"qc_{dn.lower()}",
                     units="deg")

    def emis(b):
        return Layer(f"Emis_{b}", f"Emis_{b}", "uint8", 0, 0.002, 0.49,
                     valid=(1, 255), units="1")
    return {
        "lst_day": lst("Day"), "lst_night": lst("Night"),
        "view_time_day": vt("Day"), "view_time_night": vt("Night"),
        "view_angle_day": va("Day"), "view_angle_night": va("Night"),
        "emis_31": emis(31), "emis_32": emis(32),
        "clear_day_cov": Layer("Clear_day_cov", "Clear_day_cov", "uint16", 0,
                               0.0005, valid=(1, 65535), units="1"),
        "clear_night_cov": Layer("Clear_night_cov", "Clear_night_cov",
                                 "uint16", 0, 0.0005, valid=(1, 65535),
                                 units="1"),
        "qc_day": Layer("QC_Day", "QC_Day", "uint8", 2, raw=True),
        "qc_night": Layer("QC_Night", "QC_Night", "uint8", 2, raw=True),
    }


def _mcd12q1() -> dict:
    names = ["LC_Type1", "LC_Type2", "LC_Type3", "LC_Type4", "LC_Type5",
             "LC_Prop1", "LC_Prop2", "LC_Prop3", "LC_Prop1_Assessment",
             "LC_Prop2_Assessment", "LC_Prop3_Assessment", "QC", "LW"]
    return {n.lower(): Layer(n, n, "uint8", 255, raw=True) for n in names}


GEE_MASKED = -32768


def _mcd64_gee_fix(raw: dict) -> dict:
    """Earth Engine masks unburned (0), unmapped (-1) and water (-2) in
    MCD64A1; tell them apart from ``QA`` (bit 0 land, bit 1 valid). The
    HDF stores uncertainty 0 wherever there is no burn."""
    qa = raw["qa"]
    land, ok = bits(qa, 0, 1) == 1, bits(qa, 1, 1) == 1
    for k in ("burn_date", "first_day", "last_day", "uncertainty"):
        if k not in raw:
            continue
        a = raw[k].copy()
        m = a == GEE_MASKED
        if k == "uncertainty":
            a[m] = 0
        else:
            unb = 0 if k == "burn_date" else -1
            a[m] = np.where(~land[m], -2, np.where(ok[m], unb, -1))
        raw[k] = a
    return raw


_MCD64 = {
    "burn_date": Layer("Burn Date", "BurnDate", "int16", -1, valid=(0, 366),
                       qa="qa", units="day of year (0 = unburned)"),
    "uncertainty": Layer("Burn Date Uncertainty", "Uncertainty", "uint8",
                         255, valid=(0, 254), qa="qa", units="days"),
    "first_day": Layer("First Day", "FirstDay", "int16", -1, valid=(0, 366),
                       qa="qa", units="day of year"),
    "last_day": Layer("Last Day", "LastDay", "int16", -1, valid=(0, 366),
                      qa="qa", units="day of year"),
    "qa": Layer("QA", "QA", "uint8", 0, raw=True),
}

_MOD16 = {
    "et": Layer("ET_500m", "ET", "int16", 32767, 0.1, valid=(-32767, 32700),
                qa="et_qc", units="kg m-2 per 8 days"),
    "le": Layer("LE_500m", "LE", "int16", 32767, 0.01, valid=(-32767, 32700),
                qa="et_qc", units="MJ m-2 day-1"),
    "pet": Layer("PET_500m", "PET", "int16", 32767, 0.1,
                 valid=(-32767, 32700), qa="et_qc", units="kg m-2 per 8 days"),
    "ple": Layer("PLE_500m", "PLE", "int16", 32767, 0.01,
                 valid=(-32767, 32700), qa="et_qc", units="MJ m-2 day-1"),
    "et_qc": _qa8("ET_QC_500m", "ET_QC"),
}

_MOD17 = {
    "gpp": Layer("Gpp_500m", "Gpp", "int16", 32767, 1e-4, valid=(0, 30000),
                 qa="psn_qc", units="kg C m-2 per 8 days"),
    "psn_net": Layer("PsnNet_500m", "PsnNet", "int16", 32767, 1e-4,
                     valid=(-30000, 30000), qa="psn_qc",
                     units="kg C m-2 per 8 days"),
    "psn_qc": _qa8("Psn_QC_500m", "Psn_QC"),
}

_LAI_QA = {"fparlai_qc": _modlai_bad}
_MCD43_QA = {f"quality_{_MCD43_LABEL[b]}": _mcd43_bad for b in _MCD43_BANDS}


def _lp(name):
    return f"{name}_061"


PRODUCTS: dict[str, Product] = {}
for _p in [
    Product("MCD64A1", _lp("MCD64A1"), "MODIS/061/MCD64A1", RES_500,
            _MCD64, ("burn_date", "uncertainty", "qa"), "monthly",
            {"qa": _mcd64_bad}, "Burned area, Terra+Aqua",
            gee_fix=_mcd64_gee_fix, gee_needs=("qa",)),
    Product("MCD43A3", _lp("MCD43A3"), "MODIS/061/MCD43A3", RES_500,
            _mcd43a3(), ("bsa", "wsa", "quality"),
            "daily (16-day window centred on the date)", _MCD43_QA,
            "Black/white-sky albedo, Terra+Aqua"),
    Product("MCD43A4", _lp("MCD43A4"), "MODIS/061/MCD43A4", RES_500,
            _mcd43a4(), ("nbar", "quality"),
            "daily (16-day window centred on the date)",
            {k: _mcd43_bad for k in _mcd43_quality(_MCD43_BANDS[:7])},
            "Nadir BRDF-adjusted reflectance, Terra+Aqua"),
    Product("MCD43A1", _lp("MCD43A1"), "MODIS/061/MCD43A1", RES_500,
            _mcd43a1(), ("iso", "vol", "geo", "quality"),
            "daily (16-day window centred on the date)", _MCD43_QA,
            "RossThick-LiSparse BRDF kernel weights, Terra+Aqua"),
    Product("MCD15A3H", _lp("MCD15A3H"), "MODIS/061/MCD15A3H", RES_500,
            _mcd15a3h(), ("lai", "fpar", "lai_sd", "fpar_sd", "fparlai_qc"),
            "4-day composite", _LAI_QA, "LAI/FPAR, Terra+Aqua"),
    Product("MOD15A2H", _lp("MOD15A2H"), "MODIS/061/MOD15A2H", RES_500,
            _lai(),
            ("lai", "fpar", "lai_sd", "fpar_sd", "fparlai_qc"),
            "8-day composite", _LAI_QA, "LAI/FPAR, Terra"),
    Product("MYD15A2H", _lp("MYD15A2H"), "MODIS/061/MYD15A2H", RES_500,
            _lai(),
            ("lai", "fpar", "lai_sd", "fpar_sd", "fparlai_qc"),
            "8-day composite", _LAI_QA, "LAI/FPAR, Aqua"),
    Product("MOD13A1", _lp("MOD13A1"), "MODIS/061/MOD13A1", RES_500,
            _mod13(), ("ndvi", "evi", "pixel_reliability"),
            "16-day composite", {"pixel_reliability": _mod13_bad},
            "Vegetation indices, Terra"),
    Product("MYD13A1", _lp("MYD13A1"), "MODIS/061/MYD13A1", RES_500,
            _mod13(), ("ndvi", "evi", "pixel_reliability"),
            "16-day composite", {"pixel_reliability": _mod13_bad},
            "Vegetation indices, Aqua"),
    Product("MOD11A1", _lp("MOD11A1"), "MODIS/061/MOD11A1", RES_1K,
            _mod11(), ("lst_day", "lst_night", "qc_day", "qc_night"),
            "daily", {"qc_day": _mod11_bad, "qc_night": _mod11_bad},
            "Land surface temperature/emissivity, Terra (10:30/22:30)"),
    Product("MYD11A1", _lp("MYD11A1"), "MODIS/061/MYD11A1", RES_1K,
            _mod11(), ("lst_day", "lst_night", "qc_day", "qc_night"),
            "daily", {"qc_day": _mod11_bad, "qc_night": _mod11_bad},
            "Land surface temperature/emissivity, Aqua (13:30/01:30)"),
    Product("MOD17A2HGF", _lp("MOD17A2HGF"), "MODIS/061/MOD17A2HGF", RES_500,
            _MOD17, ("gpp", "psn_net", "psn_qc"), "8-day composite",
            {"psn_qc": _modlai_bad}, "Gross/net photosynthesis, gap-filled"),
    Product("MOD16A2GF", _lp("MOD16A2GF"), "MODIS/061/MOD16A2GF", RES_500,
            _MOD16, ("et", "pet", "et_qc"), "8-day composite",
            {"et_qc": _modlai_bad}, "Evapotranspiration, gap-filled"),
    Product("MCD12Q1", _lp("MCD12Q1"), "MODIS/061/MCD12Q1", RES_500,
            _mcd12q1(), ("lc_type1", "qc"), "yearly", {},
            "Land cover types (IGBP = LC_Type1)"),
]:
    PRODUCTS[_p.name] = _p

ALIASES = {"burned_area": "MCD64A1", "albedo": "MCD43A3", "nbar": "MCD43A4",
           "brdf": "MCD43A1", "lai": "MCD15A3H", "fapar": "MCD15A3H",
           "fpar": "MCD15A3H", "ndvi": "MOD13A1", "evi": "MOD13A1",
           "lst": "MOD11A1", "gpp": "MOD17A2HGF", "et": "MOD16A2GF",
           "land_cover": "MCD12Q1", "landcover": "MCD12Q1"}


def get_product(name: str) -> Product:
    key = str(name).upper().replace("_061", "").replace(".061", "")
    key = ALIASES.get(str(name).lower(), key)
    if key not in PRODUCTS:
        raise ValueError(f"Unknown MODIS product {name!r}; supported: "
                         f"{', '.join(PRODUCTS)} (aliases: "
                         f"{', '.join(sorted(ALIASES))})")
    return PRODUCTS[key]


# ---------------------------------------------------------------------------
# Raw reads: {layer key: DN array} over the native window
# ---------------------------------------------------------------------------

def _hdf_subdatasets(path: str) -> dict[str, str]:
    """``{sds name: GDAL subdataset string}`` of an HDF4-EOS file."""
    import rasterio
    with rasterio.open(path) as f:
        return {s.rsplit(":", 1)[-1]: s for s in f.subdatasets}


def read_earthdata_raw(href: str, prod: Product, keys, win, folder: str):
    import rasterio
    from rasterio.windows import Window
    from get_eo._modis import download
    path = download(href, folder)
    sds = _hdf_subdatasets(path)
    r0, c0, nr, nc = win
    out = {}
    for k in keys:
        la = prod.layers[k]
        if la.hdf not in sds:
            raise KeyError(f"{la.hdf!r} not in {os.path.basename(path)}; "
                           f"has {sorted(sds)}")
        with rasterio.open(sds[la.hdf]) as src:
            out[k] = src.read(la.hdf_band, window=Window(c0, r0, nc, nr))
    return out


def read_gee_raw(image_id: str, prod: Product, keys, native: Bounds,
                 project: str | None = None):
    from get_eo._coarse_gee import _pixels
    from get_eo._gee import init_ee
    ee = init_ee(project, need_xee=False)
    keys = tuple(dict.fromkeys(tuple(keys) + prod.gee_needs))
    names = [prod.layers[k].gee for k in keys]
    fill = [GEE_MASKED if prod.gee_fix and k not in prod.gee_needs
            else prod.layers[k].fill for k in keys]
    img = ee.Image(image_id).select(names)
    img = img.unmask(ee.Image.constant(fill).rename(names).toDouble())
    px = _pixels(ee, img, names, native, prod.res)
    raw = {k: px[prod.layers[k].gee].astype("int32") for k in keys}
    if prod.gee_fix:
        raw = prod.gee_fix(raw)
    return {k: v.astype(prod.layers[k].dtype) for k, v in raw.items()}


# ---------------------------------------------------------------------------
# Decode, mask and grid one granule
# ---------------------------------------------------------------------------

def decode(dn: np.ndarray, la: Layer) -> np.ndarray:
    """DN -> float32 physical value, NaN outside ``valid``."""
    dn = np.asarray(dn)
    out = (dn.astype("float64") * la.scale + la.offset).astype("float32")
    if la.valid is not None:
        out[(dn < la.valid[0]) | (dn > la.valid[1])] = np.nan
    return out


@dataclass
class ProductContext:
    prod: Product
    keys: tuple                   # layer keys to return
    read_keys: tuple              # + the QA layers they need
    quality: str
    native: Bounds
    win: tuple
    out: OutGrid
    reproject: bool
    resampling: str
    folder: str
    source: str
    gee_project: str | None


def read_granule(ref: str, ctx: ProductContext) -> dict:
    t0 = time.perf_counter()
    p = ctx.prod
    if ctx.source == "gee":
        raw = read_gee_raw(ref, p, ctx.read_keys, ctx.native, ctx.gee_project)
    else:
        raw = read_earthdata_raw(ref, p, ctx.read_keys, ctx.win, ctx.folder)
    bad = {}
    if ctx.quality != "all":
        bad = {q: f(raw[q], ctx.quality) for q, f in p.qa_bad.items()
               if q in raw}
    out = {}
    for k in ctx.keys:
        la = p.layers[k]
        if la.raw:
            out[k] = raw[k]
            continue
        v = decode(raw[k], la)
        if la.qa in bad:
            v[bad[la.qa]] = np.nan
        out[k] = v
    if ctx.reproject:
        tr = OutGrid(SINU, ctx.native, p.res).transform
        out = {k: warp(v, tr, SINU, ctx.out,
                       ctx.resampling if v.dtype.kind == "f" else "nearest",
                       fill=(p.layers[k].fill
                             if v.dtype.kind != "f" else np.nan))
               for k, v in out.items()}
    log.debug("%s: read in %.1fs", ref, time.perf_counter() - t0)
    return out


def _dtype(la: Layer) -> str:
    return la.dtype if la.raw else "float32"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _select(prod: Product, layers, bands) -> tuple[str, ...]:
    outs = prod.outputs()
    want = list(prod.default if layers is None else layers)
    if unknown := [w for w in want if w not in outs]:
        raise ValueError(f"Unknown {prod.name} layers {unknown}; available: "
                         f"{list(outs)}")
    keys = [k for w in want for k in outs[w]]
    if bands is not None:
        bands = [str(b).lower() for b in bands]
        all_b = {prod.layers[k].band for k in keys} - {None}
        if unknown := set(bands) - all_b:
            raise ValueError(f"Unknown {prod.name} bands {sorted(unknown)}; "
                             f"available: {sorted(all_b)}")
        keys = [k for k in keys if prod.layers[k].band in (None, *bands)]
    return tuple(dict.fromkeys(keys))


def open_modis_product(
    product: str,
    aoi,
    start: str,
    end: str,
    *,
    layers=None,
    bands=None,
    quality: str = "good",
    source: str = "gee",
    buffer_m: float | None = None,
    crs=None,
    res: float | None = None,
    resampling: str | None = None,
    tile: str | None = None,
    download_dir: str | None = None,
    gee_project: str | None = None,
) -> xr.Dataset:
    """A MODIS land product over an AOI, as a lazy Dataset.

    Parameters
    ----------
    product : str
        Short name, e.g. ``'MCD64A1'`` (burned area), ``'MCD43A3'``
        (albedo), ``'MCD43A4'`` (NBAR), ``'MCD43A1'`` (BRDF parameters),
        ``'MCD15A3H'``/``'MOD15A2H'``/``'MYD15A2H'`` (LAI/FPAR),
        ``'MOD13A1'``/``'MYD13A1'`` (NDVI/EVI), ``'MOD11A1'``/``'MYD11A1'``
        (LST), ``'MOD17A2HGF'`` (GPP), ``'MOD16A2GF'`` (ET), ``'MCD12Q1'``
        (land cover), or an alias: 'burned_area', 'albedo', 'nbar', 'brdf',
        'lai', 'fapar', 'ndvi', 'lst', 'gpp', 'et', 'land_cover'.
        ``get_eo.MODIS_PRODUCTS`` lists them all with their layers.
    aoi, buffer_m
        As in :func:`get_eo.open_aoi`.
    start, end : str
        'YYYY-MM-DD', inclusive; products dated in the range are returned.
    layers : list of str, optional
        Output variables (default: the product's main ones). MCD43 layers
        are per band: ``bsa``/``wsa`` (MCD43A3), ``nbar`` (MCD43A4),
        ``iso``/``vol``/``geo`` (MCD43A1) and their ``quality``.
    bands : list of str, optional
        For MCD43: subset of 'b1'..'b7', 'vis', 'nir', 'shortwave'.
    quality : {'good', 'best', 'all'}
        QA masking of the value layers. 'good' keeps the main retrieval
        (LAI: main algorithm, saturated allowed; MCD43: full or magnitude
        inversion; MOD13: reliability good/marginal; MOD11: produced with
        LST error <= 2 K; MCD64A1: valid land data), 'best' only the
        highest quality, 'all' masks only fill values. The QA layers are
        returned untouched either way.
    source : {'gee', 'earthdata'}
        Earth Engine (default; only the AOI window is transferred) or NASA
        LP DAAC (``~/.netrc``; the HDF4 tile is downloaded, 1 to 80 MB,
        into ``download_dir``).
    crs, res, resampling
        Output grid, as in :func:`get_eo.open_coarse`. Default: the
        product's native sinusoidal grid (463 m, MOD11 926 m). Value layers
        use ``resampling`` (default 'average' when coarsening by 1.5x or
        more, else 'nearest'); QA and class layers are always nearest.
    tile : str, optional
        Restrict the read to this sinusoidal tile. By default Earth Engine
        covers the whole AOI, and Earthdata uses the tile with best coverage.
    download_dir, gee_project
        As in :func:`get_eo.open_coarse`.

    Returns
    -------
    xr.Dataset
        One variable per layer on (time, y, x), or (time, band, y, x) for
        per-band MCD43 layers; ``inside_aoi`` (y, x); ``item_id`` along
        time. Value layers are float32 in physical units (``units`` attr)
        and NaN where masked; QA/class layers keep their stored integers.
    """
    from get_eo._aoi import resolve_aoi
    from get_eo._coarse import default_cache_dir
    from get_eo._modis import (
        _expand, data_href, granule_date, granule_tile, search_gridded, tile_grid,
        tiles_for,
    )
    prod = get_product(product)
    if quality not in QUALITY_LEVELS:
        raise ValueError(f"quality must be one of {QUALITY_LEVELS}")
    if source not in ("gee", "earthdata"):
        raise ValueError("source must be 'gee' or 'earthdata'")
    keys = _select(prod, layers, bands)
    need_qa = {prod.layers[k].qa for k in keys} - {None}
    read_keys = tuple(dict.fromkeys(keys + tuple(sorted(need_qa))))

    geom = resolve_aoi(aoi, buffer_m)
    reproj = crs is not None or res is not None
    out = target_grid(geom, crs, res or prod.res) if reproj else None
    footprint = grid_footprint(out) if reproj else geom

    if source == "gee":
        from get_eo._coarse_gee import image_date, search_gee
        found = search_gee(footprint, start, end, {prod.name: None},
                           gee_project, collections={prod.name: prod.gee})
        have = tiles_for(footprint)
    else:
        from get_eo._env import check_earthdata_login
        check_earthdata_login()
        found = search_gridded(footprint, start, end,
                               {prod.name: (prod.cmr, prod.name, None)})
        # CMR matches composites that *overlap* the range; keep those
        # dated in it, as Earth Engine's filterDate does
        lo, hi = np.datetime64(start), np.datetime64(end)
        found = [(p_, it) for p_, it in found
                 if lo <= granule_date(it.id) <= hi]
        have = {granule_tile(it.id) for _, it in found}
    if not found:
        raise LookupError(f"No {prod.name} granules over the AOI between "
                          f"{start} and {end}")
    if source == "gee" and tile is None:
        chosen = next(iter(have)) if len(have) == 1 else None
        # The global Earth Engine mosaic shares the MODIS tile grid origin.
        origin = tile_grid("h00v00", RES_1K)
        g1k = replace(origin, nx=36 * origin.nx, ny=18 * origin.ny)
        gp = tile_grid("h00v00", prod.res)
    else:
        chosen = tile
        if chosen is None:
            cands = {t: tile_grid(t, RES_1K)
                     for t in (tiles_for(footprint) & have) or have}
            chosen = choose_tile(footprint, cands)
        g1k, gp = tile_grid(chosen, RES_1K), tile_grid(chosen, prod.res)
    native = aoi_bounds(footprint, g1k, RES_1K)
    if reproj:
        native = _expand(native, g1k, 2)
    else:
        out = OutGrid(SINU, native, prod.res)
    if resampling is None:
        resampling = ("average" if reproj and out.res >= 1.5 * prod.res
                      else "nearest")
    ctx = ProductContext(
        prod, keys, read_keys, quality, native, native.pixel_window(gp), out,
        reproj, resampling,
        os.path.join(download_dir or default_cache_dir(), prod.name.lower()),
        source, gee_project)

    if source == "gee":
        gran = [(image_date(t), iid, iid) for _, iid, t in found]
    else:
        gran = [(granule_date(it.id), it.id, data_href(it))
                for _, it in found if granule_tile(it.id) == chosen]
    gran.sort()
    log.info("%s: %d granules over %s (%s)", prod.name, len(gran),
             chosen or "the AOI", source)
    return _assemble(prod, ctx, gran, geom, chosen)


def _assemble(prod: Product, ctx: ProductContext, gran, geom, tile):
    ny, nx = ctx.out.shape
    stacks = {k: [] for k in ctx.keys}
    for _, _, ref in gran:
        d = dask.delayed(read_granule)(ref, ctx)
        for k in ctx.keys:
            stacks[k].append(da.from_delayed(d[k], (ny, nx),
                                             _dtype(prod.layers[k])))
    x, y = ctx.out.coords()
    dv, bands_of = {}, {}
    for k in ctx.keys:
        la = prod.layers[k]
        arr = da.stack(stacks[k])
        if la.group is None:
            dv[k] = xr.DataArray(arr, dims=("time", "y", "x"),
                                 attrs=_attrs(la))
        else:
            bands_of.setdefault(la.group, []).append((la.band, arr, la))
    for g, items in bands_of.items():
        dv[g] = xr.DataArray(
            da.stack([a for _, a, _ in items], axis=1),
            dims=("time", "band", "y", "x"),
            coords={"band": [b for b, _, _ in items]},
            attrs=_attrs(items[0][2]))
    ds = xr.Dataset(dv)
    ds = ds.assign_coords(
        time=np.array([t for t, _, _ in gran], "datetime64[ns]"),
        x=x, y=y, item_id=("time", [i for _, i, _ in gran]))
    if "band" in ds.dims:
        ds = ds.assign_coords(wl_centre=("band", np.array(
            [MCD43_WL.get(b, np.nan) for b in ds.band.values], "float32")))
    ds["inside_aoi"] = (("y", "x"), aoi_mask(geom, ctx.out.bounds,
                                             ctx.out.crs, ctx.out.res))
    ds.attrs = dict(
        product=prod.name, description=prod.description, period=prod.period,
        source=ctx.source, quality=ctx.quality,
        resolution_m=ctx.out.res,
        resampling=ctx.resampling if ctx.reproject else "none (native grid)",
        time_note=f"product date ({prod.period})")
    if tile is not None:
        ds.attrs["tile"] = tile
    return ds.rio.write_crs(ctx.out.crs)


def _attrs(la: Layer) -> dict:
    a = {"units": la.units} if la.units else {}
    if la.raw:
        a["description"] = f"stored integers of {la.hdf!r}"
        a["_fill_dn"] = la.fill
    if la.qa:
        a["qa_layer"] = la.qa
    return a
