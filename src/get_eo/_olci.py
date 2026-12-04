"""Sentinel-3 OLCI surface reflectance from the SYN L2 product (SY_2_SYN).

OLCI's only operational *surface* reflectance is the Synergy product
(``SDR_OaXX`` with per-pixel error ``SDR_OaXX_err``, 16 OLCI bands at
300 m). It is a swath product: each granule is about 3 minutes of orbit
in instrument geometry, with per-pixel latitude/longitude. It is read from
Microsoft Planetary Computer (``sentinel-3-synergy-syn-l2-netcdf``, no
account; netCDF-4 files read with HTTP range requests) and resampled onto
an output grid.

eof read OLCI L1 TOA radiance from Earth Engine with a placeholder
scaling; that is not used here.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import pystac_client
import requests
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

from get_eo._coarse import (
    Granule, OutGrid, SwathMap, assemble, grid_footprint, target_grid,
    wrap360,
)
from get_eo._coarse_qa import (
    OLCI_DEFAULT, OLCI_FLAG_LAYERS, OLCI_TESTS_BY_NAME, flag_table,
    olci_tests, pixel_mask,
)
from get_eo._env import _planetary_token
from get_eo._geometry import fill_nearest
from get_eo._log import timed
from get_eo._uncertainty import s2_sigma

log = logging.getLogger(__name__)

PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
SYN_COLLECTION = "sentinel-3-synergy-syn-l2-netcdf"
NATIVE_RES = 300.0
TP_STEP = 64            # tie points every 64 columns, every row

OLCI_BANDS = ("Oa01", "Oa02", "Oa03", "Oa04", "Oa05", "Oa06", "Oa07",
              "Oa08", "Oa09", "Oa10", "Oa11", "Oa12", "Oa16", "Oa17",
              "Oa18", "Oa21")
OLCI_WL = {"Oa01": 400.0, "Oa02": 412.5, "Oa03": 442.5, "Oa04": 490.0,
           "Oa05": 510.0, "Oa06": 560.0, "Oa07": 620.0, "Oa08": 665.0,
           "Oa09": 673.75, "Oa10": 681.25, "Oa11": 708.75, "Oa12": 753.75,
           "Oa16": 778.75, "Oa17": 865.0, "Oa18": 885.0, "Oa21": 1020.0}
QA_DTYPES = {"cloud_flags": "uint8", "olc_flags": "uint16",
             "syn_flags": "uint16"}
_TP_ANGLES = {"sza": "SZA", "saa": "SAA", "vza": "OLC_VZA", "vaa": "OLC_VAA"}


def _sign(href: str) -> str:
    return f"{href}?{_planetary_token(SYN_COLLECTION)}"


def search_syn(aoi: BaseGeometry, start: str, end: str,
               platforms=None) -> list[Granule]:
    """SYN granules over the AOI; NT (non-time-critical) preferred over NR
    when both exist for one acquisition."""
    from get_eo._search import _datetime_range
    with timed(log, "SYN STAC search on Planetary Computer (%s..%s)",
               start, end):
        client = pystac_client.Client.open(PC_STAC)
        found = list(client.search(
            collections=[SYN_COLLECTION], intersects=aoi.__geo_interface__,
            datetime=_datetime_range(start, end)).items())
    best: dict[tuple, object] = {}
    for it in found:
        plat = str(it.properties.get("platform", "")).lower()
        if platforms and plat not in platforms:
            continue
        if it.geometry is not None and not shape(it.geometry).intersects(aoi):
            continue
        key = (plat, it.properties.get("start_datetime"))
        rank = (it.properties.get("s3:processing_timeliness") == "NT", it.id)
        if key not in best or rank > best[key][0]:
            best[key] = (rank, it)
    out = [Granule(id=it.id, platform=plat,
                   time=np.datetime64(it.datetime.replace(tzinfo=None), "ns"),
                   ref={k: a.href for k, a in it.assets.items()})
           for (plat, _), (_, it) in best.items()]
    log.info("SYN: %d granules found, %d kept", len(found), len(out))
    return out


@dataclass
class OlciContext:
    bands: tuple
    mask: tuple
    out: OutGrid
    footprint_lonlat: tuple          # (w, s, e, n) with margin
    resampling: str
    min_clear: float


def _open(href, session):
    import h5py
    from get_eo._httprange import RangeFile
    f = RangeFile(_sign(href), session, block=128 * 1024)
    return f, h5py.File(f, "r")


def _empty(ctx: OlciContext) -> dict:
    ny, nx = ctx.out.shape
    nb = len(ctx.bands)
    nan = np.full((nb, ny, nx), np.nan, "float32")
    return dict(obs=nan, obs_unc=nan.copy(), valid=np.zeros((ny, nx), bool),
                qa={k: np.zeros((ny, nx), v) for k, v in QA_DTYPES.items()},
                **{k: np.full((ny, nx), np.nan, "float32") for k in _TP_ANGLES})


def _tp_window(tp: dict, nrow: int, ncol: int, bbox):
    """Image (rows, cols) slices covering ``bbox`` (lon/lat), from the tie
    points. ``None`` if the granule misses it."""
    w, s, e, n = bbox
    inside = ((tp["lon"] >= w) & (tp["lon"] <= e)
              & (tp["lat"] >= s) & (tp["lat"] <= n))
    if not inside.any():
        return None
    r, j = np.nonzero(inside)
    r0, r1 = max(r.min() - 3, 0), min(r.max() + 4, nrow)
    c0 = max((j.min() - 1) * TP_STEP, 0)
    c1 = min((j.max() + 1) * TP_STEP + 1, ncol)
    return slice(int(r0), int(r1)), slice(int(c0), int(c1))


def _interp_cols(a: np.ndarray, cols: np.ndarray, azimuth: bool):
    """Tie-point rows (n, ntp) -> image columns ``cols`` (linear)."""
    xp = np.arange(a.shape[1]) * TP_STEP
    def lin(v):
        j = np.clip(np.searchsorted(xp, cols) - 1, 0, len(xp) - 2)
        t = ((cols - xp[j]) / TP_STEP)[None, :]
        return v[:, j] * (1 - t) + v[:, j + 1] * t
    if azimuth:
        r = np.radians(a)
        return wrap360(np.degrees(np.arctan2(lin(np.sin(r)), lin(np.cos(r)))))
    return lin(a)


def read_syn(g: Granule, ctx: OlciContext) -> dict:
    """One SYN granule onto the output grid."""
    from get_eo._httprange import chunk_ranges
    t0 = time.perf_counter()
    s = requests.Session()
    a = g.ref

    # tie points: whole file (2 MB) -> window
    f, h = _open(a["tiepoints-olci"], s)
    try:
        ntp = h["OLC_TP_lat"].shape[0]
        raw = {k: h[v][:] for k, v in dict(
            lat="OLC_TP_lat", lon="OLC_TP_lon", **_TP_ANGLES).items()}
    finally:
        h.close(); f.close()

    gf, gh = _open(a["geolocation"], s)
    try:
        nrow, ncol = gh["lat"].shape
        ntc = ntp // nrow
        tp = {k: np.where(v == np.iinfo(v.dtype).min, np.nan, v * 1e-6)
              .reshape(ntc, nrow).T for k, v in raw.items()}
        win = _tp_window(tp, nrow, ncol, ctx.footprint_lonlat)
        if win is None:
            log.info("%s: AOI not in swath", g.id)
            return _empty(ctx)
        rs, cs = win
        gf.prefetch(chunk_ranges(gh["lat"], rs, cs)
                    + chunk_ranges(gh["lon"], rs, cs))
        lat = gh["lat"][rs, cs].astype("float64")
        lon = gh["lon"][rs, cs].astype("float64")
        fill = np.iinfo(np.int32).min
        lat = np.where(lat == fill, np.nan, lat * 1e-6)
        lon = np.where(lon == fill, np.nan, lon * 1e-6)
    finally:
        gh.close(); gf.close()

    # flags
    ff, fh = _open(a["syn-flags"], s)
    try:
        ff.prefetch([r for k in OLCI_FLAG_LAYERS
                     for r in chunk_ranges(fh[k], rs, cs)])
        qa = {v: fh[k][rs, cs] for k, v in OLCI_FLAG_LAYERS.items()}
        table = flag_table({OLCI_FLAG_LAYERS[k]: dict(fh[k].attrs)
                            for k in OLCI_FLAG_LAYERS})
    finally:
        fh.close(); ff.close()

    # bands (+ error)
    obs, unc = [], []
    for b in ctx.bands:
        bf, bh = _open(a[f"syn-{b.lower()}-reflectance"], s)
        try:
            v, e = bh[f"SDR_{b}"], bh[f"SDR_{b}_err"]
            bf.prefetch(chunk_ranges(v, rs, cs) + chunk_ranges(e, rs, cs))
            for d, lst in ((v, obs), (e, unc)):
                dn = d[rs, cs]
                sc = float(np.atleast_1d(d.attrs.get("scale_factor", 1e-4))[0])
                fv = np.atleast_1d(d.attrs.get("_FillValue", -10000))[0]
                lo = np.atleast_1d(d.attrs.get("valid_min", -32767))[0]
                hi = np.atleast_1d(d.attrs.get("valid_max", 32767))[0]
                x = dn.astype("float32") * np.float32(sc)
                # outside valid_min..max is unusable: e.g. SDR_err in the
                # 2020 (IPF 06.20) files is ~1.8, far above valid_max
                x[(dn == fv) | (dn < lo) | (dn > hi)] = np.nan
                lst.append(x)
        finally:
            bh.close(); bf.close()
    obs, unc = np.stack(obs), np.stack(unc)
    # product error where usable, else the parametric model used for
    # MODIS/VIIRS
    unc = np.where(np.isfinite(unc), unc, s2_sigma(obs)).astype("float32")

    bad = pixel_mask(olci_tests(table), ctx.mask, qa)
    good = ~bad & np.isfinite(obs).any(axis=0)
    obs[:, ~good] = np.nan
    unc[:, ~good] = np.nan

    cols = np.arange(cs.start, cs.stop)
    ang = {k: _interp_cols(tp[k][rs], cols, k in ("saa", "vaa"))
           for k in _TP_ANGLES}

    sm = SwathMap.build(lon, lat, ctx.out, ctx.resampling, NATIVE_RES)
    frac = sm.fraction(good)
    ok = np.nan_to_num(frac) >= ctx.min_clear
    o = np.stack([sm.apply(x) for x in obs])
    u = np.stack([sm.apply(x) for x in unc])
    # 'average': u is the mean pixel error, not reduced by sqrt(n) (errors
    # of neighbouring pixels are strongly correlated); conservative.
    o[:, ~ok] = np.nan
    u[:, ~ok] = np.nan
    qa_out = {k: sm.apply(v, fill=0) for k, v in qa.items()}
    ang_out = {}
    for k, v in ang.items():
        if k in ("saa", "vaa"):
            r = np.radians(v)
            ang_out[k] = wrap360(np.degrees(np.arctan2(
                sm.apply(np.sin(r)), sm.apply(np.cos(r)))))
        else:
            ang_out[k] = sm.apply(v)
        ang_out[k] = fill_nearest(ang_out[k]).astype("float32")
    log.debug("%s: read in %.1fs", g.id, time.perf_counter() - t0)
    return dict(obs=o.astype("float32"), obs_unc=u.astype("float32"),
                valid=ok, qa=qa_out, **ang_out)


def open_olci(geom: BaseGeometry, start: str, end: str, *, platforms=None,
              bands=None, mask=None, crs=None, res=None,
              resampling: str | None = None, min_clear: float = 0.5):
    """Lazy OLCI SYN Dataset (see :func:`get_eo.open_coarse`)."""
    bands = tuple(bands or OLCI_BANDS)
    if unknown := set(bands) - set(OLCI_WL):
        raise ValueError(f"Unknown OLCI bands {sorted(unknown)}; "
                         f"available: {list(OLCI_WL)}")
    mask = OLCI_DEFAULT if mask is None else tuple(mask)
    if unknown := set(mask) - set(OLCI_TESTS_BY_NAME):
        raise ValueError(f"Unknown OLCI mask flags {sorted(unknown)}; "
                         f"available: {sorted(OLCI_TESTS_BY_NAME)}")
    plats = None
    if platforms:
        plats = {p.lower().replace("s3", "sentinel-3").replace("sentinel3", "sentinel-3")
                 for p in platforms}
    out = target_grid(geom, crs, res or NATIVE_RES)
    if resampling is None:
        resampling = "average" if out.res >= 1.5 * NATIVE_RES else "nearest"
    fp = grid_footprint(out)
    w, s, e, n = fp.bounds
    m = 0.02                         # about 2 km margin
    ctx = OlciContext(bands, mask, out, (w - m, s - m, e + m, n + m),
                      resampling, min_clear)
    granules = search_syn(fp, start, end, plats)
    if not granules:
        raise LookupError(f"No Sentinel-3 SYN granules over the AOI between "
                          f"{start} and {end}")
    x, y = out.coords()
    return assemble(
        granules, lambda g: read_syn(g, ctx), grid=out, ax=x, ay=y,
        bands=bands, wl=[OLCI_WL[b] for b in bands], qa_dtypes=QA_DTYPES,
        aoi=geom,
        attrs=dict(sensor="olci", product="S3 SY_2_SYN (OLCI SDR)",
                   source="planetary", tile="", mask_flags=",".join(mask),
                   resampling=resampling,
                   obs_unc_model=("SDR_OaXX_err from the SYN product where within its "
                                  "valid range, else sqrt(0.005**2 + (0.05*rho)**2)"),
                   time_note="granule centre time (granules are 3 min)"))
