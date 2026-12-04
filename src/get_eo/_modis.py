"""MODIS (MOD09GA/MYD09GA) and VIIRS (VNP09GA/VJ109GA) daily surface
reflectance from NASA Earthdata (LP DAAC cloud) or Earth Engine
(:mod:`get_eo._coarse_gee`), on the native sinusoidal 500 m tile grid.

* MODIS granules are HDF4, which cannot be read remotely: each granule
  (about 95 MB per tile-day) is downloaded once into ``download_dir`` and
  read from there. Downloads happen at compute time, in the dask tasks.
* VIIRS granules are HDF5, chunked in 30-row strips: only the chunks
  covering the AOI are fetched with HTTP range requests (a few MB).

Both need ``machine urs.earthdata.nasa.gov login ... password ...`` in
``~/.netrc``.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from dataclasses import dataclass

import numpy as np
import pystac_client
import requests
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry

from get_eo._coarse import (
    SINU, OutGrid, Granule, assemble, grid_footprint, nominal_time,
    sinu_tile_of, sinu_tile_origin, target_grid, warp, warp_angles, wrap360,
)
from get_eo._coarse_qa import (
    MODIS_DEFAULT, MODIS_TESTS, VIIRS_DEFAULT, VIIRS_TESTS, modis_band_mask,
    pixel_mask, viirs_band_mask,
)
from get_eo._geometry import fill_nearest
from get_eo._grid import Bounds, TileGrid, aoi_bounds, aoi_to_crs
from get_eo._log import short_href, timed
from get_eo._search import CMR_STAC_URL, _datetime_range, choose_tile
from get_eo._uncertainty import s2_sigma

log = logging.getLogger(__name__)

RES_500 = 463.31271652777775
RES_1K = 2 * RES_500

# platform -> (CMR STAC collection, product short name, local overpass
# hour used for the nominal time stamp)
MODIS_PLATFORMS = {"terra": ("MOD09GA_061", "MOD09GA", 10.5),
                   "aqua": ("MYD09GA_061", "MYD09GA", 13.5)}
VIIRS_PLATFORMS = {"snpp": ("VNP09GA_002", "VNP09GA", 13.5),
                   "noaa20": ("VJ109GA_002", "VJ109GA", 13.5)}

MODIS_BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07")
MODIS_WL = {"B01": 645.0, "B02": 858.5, "B03": 469.0, "B04": 555.0,
            "B05": 1240.0, "B06": 1640.0, "B07": 2130.0}
VIIRS_BANDS = ("I1", "I2", "I3", "M1", "M2", "M3", "M4", "M5", "M7", "M8",
               "M10", "M11")
VIIRS_WL = {"I1": 640.0, "I2": 865.0, "I3": 1610.0, "M1": 412.0,
            "M2": 445.0, "M3": 488.0, "M4": 555.0, "M5": 672.0, "M7": 865.0,
            "M8": 1240.0, "M10": 1610.0, "M11": 2250.0}
VIIRS_QA = tuple(f"qf{i}" for i in range(1, 8))

_ANGLE_LAYERS = {"sza": "SolarZenith_1", "saa": "SolarAzimuth_1",
                 "vza": "SensorZenith_1", "vaa": "SensorAzimuth_1"}
_TILE_RE = re.compile(r"\.h(\d\d)v(\d\d)\.")
_DATE_RE = re.compile(r"\.A(\d{4})(\d{3})\.")


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def granule_tile(gid: str) -> str:
    m = _TILE_RE.search(gid)
    if not m:
        raise ValueError(f"No sinusoidal tile in {gid!r}")
    return f"h{m.group(1)}v{m.group(2)}"


def granule_date(gid: str) -> np.datetime64:
    m = _DATE_RE.search(gid)
    if not m:
        raise ValueError(f"No acquisition date in {gid!r}")
    return (np.datetime64(f"{m.group(1)}-01-01")
            + np.timedelta64(int(m.group(2)) - 1, "D"))


def data_href(item) -> str:
    for a in item.assets.values():
        if a.href.startswith("https://") and a.href.endswith((".hdf", ".h5")):
            return a.href
    raise LookupError(f"No HTTPS data asset in {item.id}")


def search_gridded(aoi: BaseGeometry, start: str, end: str,
                   platforms: dict) -> list[tuple[str, object]]:
    """``[(platform, item), ...]`` touching the AOI, latest build per
    (platform, day, tile)."""
    client = pystac_client.Client.open(CMR_STAC_URL)
    best: dict[tuple, tuple] = {}
    for plat, (coll, _, _) in platforms.items():
        with timed(log, "%s STAC search on CMR (%s..%s)", coll, start, end):
            found = list(client.search(
                collections=[coll], bbox=aoi.bounds,
                datetime=_datetime_range(start, end)).items())
        for it in found:
            if it.geometry is not None and not shape(it.geometry).intersects(aoi):
                continue
            key = (plat, str(granule_date(it.id)), granule_tile(it.id))
            if key not in best or it.id > best[key][1].id:
                best[key] = (plat, it)
        log.info("%s: %d granules", coll, len(found))
    return list(best.values())


def tile_grid(tile: str, res: float) -> TileGrid:
    h, v = int(tile[1:3]), int(tile[4:6])
    x0, y0 = sinu_tile_origin(h, v)
    n = int(round(1111950.519667 / res))
    return TileGrid(SINU, x0, y0, res, n, n)


def tiles_for(geom: BaseGeometry) -> set[str]:
    g = aoi_to_crs(geom, SINU)
    xmin, ymin, xmax, ymax = g.bounds
    out = set()
    for x in (xmin, xmax):
        for y in (ymin, ymax):
            h, v = sinu_tile_of(x, y)
            out.add(f"h{h:02d}v{v:02d}")
    return out


# ---------------------------------------------------------------------------
# Raw reads: {layer: array} for a 500 m window and a 1 km window
# ---------------------------------------------------------------------------

_SESSIONS = threading.local()


def earthdata_session() -> requests.Session:
    """Per-thread session; ``~/.netrc`` supplies the Earthdata login on the
    redirect to urs.earthdata.nasa.gov, and the cookies are kept."""
    s = getattr(_SESSIONS, "s", None)
    if s is None:
        s = _SESSIONS.s = requests.Session()
    return s


def download(href: str, folder: str, tries: int = 3) -> str:
    """Download ``href`` into ``folder`` unless already there; return the path."""
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, href.rsplit("/", 1)[-1])
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    for k in range(tries):
        try:
            t0 = time.perf_counter()
            with earthdata_session().get(href, stream=True, timeout=300) as r:
                r.raise_for_status()
                tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.part"
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            os.replace(tmp, path)
            log.info("downloaded %s (%.0f MB) in %.1fs", short_href(href),
                     os.path.getsize(path) / 1e6, time.perf_counter() - t0)
            return path
        except (requests.RequestException, OSError) as err:
            log.warning("download of %s failed (attempt %d/%d): %s",
                        short_href(href), k + 1, tries, err)
            if k == tries - 1:
                raise
            time.sleep(2.0 * (k + 1))
    raise RuntimeError("unreachable")


def _read_modis_raw(href, win500, win1k, bands, folder):
    import rasterio
    from rasterio.windows import Window
    path = download(href, folder)

    def rd(grid, layer, win):
        r0, c0, nr, nc = win
        sds = f'HDF4_EOS:EOS_GRID:"{path}":{grid}:{layer}'
        with rasterio.open(sds) as src:
            return src.read(1, window=Window(c0, r0, nc, nr))

    g5, g1 = "MODIS_Grid_500m_2D", "MODIS_Grid_1km_2D"
    r500 = {b: rd(g5, f"sur_refl_b{b[1:]}_1", win500) for b in bands}
    r500["qc_500m"] = rd(g5, "QC_500m_1", win500)
    r1k = {"state_1km": rd(g1, "state_1km_1", win1k)}
    r1k.update({k: rd(g1, v, win1k) for k, v in _ANGLE_LAYERS.items()})
    return r500, r1k


def _read_viirs_raw(href, win500, win1k, bands):
    import h5py
    from get_eo._httprange import RangeFile, chunk_ranges
    f = RangeFile(href, earthdata_session())
    g5 = "HDFEOS/GRIDS/VIIRS_Grid_500m_2D/Data Fields/"
    g1 = "HDFEOS/GRIDS/VIIRS_Grid_1km_2D/Data Fields/"
    want = []            # (key, is_500m, path)
    for b in bands:
        want.append((b, b.startswith("I"), (g5 if b.startswith("I") else g1)
                     + f"SurfReflect_{b}_1"))
    want += [(q, False, g1 + f"SurfReflect_QF{q[2:]}_1") for q in VIIRS_QA]
    want += [(k, False, g1 + v) for k, v in _ANGLE_LAYERS.items()]
    r500, r1k = {}, {}
    try:
        h = h5py.File(f, "r")
        try:
            dsets, ranges = {}, []
            for key, is5, p in want:
                r0, c0, nr, nc = win500 if is5 else win1k
                d = h[p]
                dsets[key] = (d, slice(r0, r0 + nr), slice(c0, c0 + nc), is5)
                ranges += chunk_ranges(d, *dsets[key][1:3])
            f.prefetch(ranges)              # all chunks in parallel
            for key, (d, rs, cs, is5) in dsets.items():
                (r500 if is5 else r1k)[key] = d[rs, cs]
        finally:
            h.close()
    finally:
        log.debug("VIIRS %s: %d range requests, %.1f MB", short_href(href),
                  f.nreq, f.nbytes / 1e6)
        f.close()
    return r500, r1k


# ---------------------------------------------------------------------------
# Granule -> masked arrays on the output grid
# ---------------------------------------------------------------------------

def _refl(dn) -> np.ndarray:
    dn = np.asarray(dn)
    out = dn.astype("float32") * np.float32(1e-4)
    out[(dn < -100) | (dn > 16000)] = np.nan
    return out


def _angle(dn, azimuth: bool) -> np.ndarray:
    dn = np.asarray(dn)
    a = dn.astype("float32") * np.float32(0.01)
    a[(dn <= -32767) | (np.abs(dn) > 18000)] = np.nan
    return wrap360(a).astype("float32") if azimuth else a


def _rep2(a):
    return np.repeat(np.repeat(a, 2, 0), 2, 1)


@dataclass
class GriddedContext:
    sensor: str                      # 'modis' | 'viirs'
    bands: tuple
    mask: tuple
    win500: tuple
    win1k: tuple
    native: Bounds                  # native window (sinusoidal)
    out: OutGrid
    reproject: bool
    resampling: str
    min_clear: float
    folder: str
    source: str = "earthdata"        # 'earthdata' | 'gee'
    gee_project: str | None = None


def read_gridded(g: Granule, ctx: GriddedContext) -> dict:
    """One granule: read, decode, mask and (optionally) reproject."""
    t0 = time.perf_counter()
    if ctx.source == "gee":
        from get_eo._coarse_gee import read_gee_raw
        r500, r1k = read_gee_raw(g.ref, ctx.sensor, ctx.native, ctx.bands,
                                 RES_500, RES_1K, ctx.gee_project)
    elif ctx.sensor == "modis":
        r500, r1k = _read_modis_raw(g.ref, ctx.win500, ctx.win1k, ctx.bands,
                                    ctx.folder)
    else:
        r500, r1k = _read_viirs_raw(g.ref, ctx.win500, ctx.win1k, ctx.bands)
    if ctx.sensor == "modis":
        qa = {"state_1km": _rep2(r1k["state_1km"]),
              "qc_500m": r500["qc_500m"]}
        tests = MODIS_TESTS
    else:
        qa = {q: _rep2(r1k[q]) for q in VIIRS_QA}
        tests = VIIRS_TESTS
    obs = np.stack([_refl(r500[b]) if b in r500 else _rep2(_refl(r1k[b]))
                    for b in ctx.bands])
    good = ~pixel_mask(tests, ctx.mask, qa) & np.isfinite(obs).any(axis=0)
    for i, b in enumerate(ctx.bands):
        bad = (modis_band_mask(qa["qc_500m"], int(b[1:]))
               if ctx.sensor == "modis" else viirs_band_mask(qa, b))
        obs[i][bad] = np.nan
    obs[:, ~good] = np.nan
    ang = {k: _angle(r1k[k], k in ("saa", "vaa")) for k in _ANGLE_LAYERS}

    if ctx.reproject:
        nb = ctx.native
        tr5 = OutGrid(SINU, nb, RES_500).transform
        tr1 = OutGrid(SINU, nb, RES_1K).transform
        obs = warp(obs, tr5, SINU, ctx.out, ctx.resampling)
        frac = warp(good.astype("float32"), tr5, SINU, ctx.out,
                    "average" if ctx.resampling == "average" else "nearest")
        good = np.nan_to_num(frac) >= ctx.min_clear
        obs[:, ~good] = np.nan
        qa = {k: warp(v, tr5, SINU, ctx.out, fill=np.iinfo(v.dtype).max)
              for k, v in qa.items()}
        ang = warp_angles(ang, tr1, SINU, ctx.out)
    else:
        ang = {k: fill_nearest(v) for k, v in ang.items()}

    log.debug("%s: read in %.1fs", g.id, time.perf_counter() - t0)
    return dict(obs=obs.astype("float32"),
                obs_unc=s2_sigma(obs).astype("float32"),
                valid=good, qa=qa,
                **{k: v.astype("float32") for k, v in ang.items()})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def _expand(b: Bounds, grid: TileGrid, n: int) -> Bounds:
    """Grow ``b`` by ``n`` cells of ``grid`` each side, clipped to the tile."""
    gx0, gy0, gx1, gy1 = grid.bounds
    d = n * grid.res
    return Bounds(max(b.xmin - d, gx0), max(b.ymin - d, gy0),
                  min(b.xmax + d, gx1), min(b.ymax + d, gy1))


def open_gridded(sensor: str, geom: BaseGeometry, start: str, end: str, *,
                 platforms=None, bands=None, mask=None, crs=None, res=None,
                 resampling: str | None = None, min_clear: float = 0.5,
                 tile: str | None = None, download_dir: str | None = None,
                 source: str = "gee", gee_project: str | None = None):
    """Lazy MODIS or VIIRS Dataset (see :func:`get_eo.open_coarse`)."""
    if source not in ("earthdata", "gee"):
        raise ValueError(f"Unknown {sensor} source {source!r}; "
                         "supported: 'earthdata', 'gee'")
    from get_eo._coarse import default_cache_dir
    allp = MODIS_PLATFORMS if sensor == "modis" else VIIRS_PLATFORMS
    plats = {p: allp[p] for p in (platforms or allp)}
    bands = tuple(bands or (MODIS_BANDS if sensor == "modis" else VIIRS_BANDS))
    wl_tab = MODIS_WL if sensor == "modis" else VIIRS_WL
    if unknown := set(bands) - set(wl_tab):
        raise ValueError(f"Unknown {sensor} bands {sorted(unknown)}; "
                         f"available: {list(wl_tab)}")
    mask = tuple(MODIS_DEFAULT if sensor == "modis" else VIIRS_DEFAULT
                 ) if mask is None else tuple(mask)
    tests = MODIS_TESTS if sensor == "modis" else VIIRS_TESTS
    if unknown := set(mask) - set(tests):
        raise ValueError(f"Unknown {sensor} mask flags {sorted(unknown)}; "
                         f"available: {sorted(tests)}")

    reproj = crs is not None or res is not None
    out = target_grid(geom, crs, res or RES_500) if reproj else None
    footprint = grid_footprint(out) if reproj else geom

    if source == "gee":
        from get_eo._coarse_gee import image_date, search_gee
        found = search_gee(footprint, start, end, plats, gee_project)
        have = tiles_for(footprint)
    else:
        found = search_gridded(footprint, start, end, plats)
        have = {granule_tile(it.id) for _, it in found}
    if not found:
        raise LookupError(f"No {sensor} granules over the AOI between "
                          f"{start} and {end}")
    cands = {t: tile_grid(t, RES_1K) for t in (tiles_for(footprint) & have)
             or have}
    chosen = tile or choose_tile(footprint, cands)
    log.info("%s: using sinusoidal tile %s", sensor, chosen)
    g1k, g500 = tile_grid(chosen, RES_1K), tile_grid(chosen, RES_500)

    native = aoi_bounds(footprint, g1k, RES_1K)
    if reproj:
        native = _expand(native, g1k, 2)
    else:
        out = OutGrid(SINU, native, RES_500)
    ax, ay = (out.coords() if reproj else native.coords(RES_1K))

    if resampling is None:
        resampling = ("average" if reproj and out.res >= 1.5 * RES_500
                      else "nearest")
    folder = os.path.join(download_dir or default_cache_dir(), sensor)
    ctx = GriddedContext(sensor, bands, mask, native.pixel_window(g500),
                         native.pixel_window(g1k), native, out, reproj,
                         resampling, min_clear, folder, source, gee_project)

    lon = geom.centroid.x
    if source == "gee":
        granules = [Granule(id=iid, platform=plat,
                            time=nominal_time(image_date(t), lon,
                                              plats[plat][2]),
                            ref=iid)
                    for plat, iid, t in found]
    else:
        granules = [Granule(id=it.id, platform=plat,
                            time=nominal_time(granule_date(it.id), lon,
                                              plats[plat][2]),
                            ref=data_href(it))
                    for plat, it in found if granule_tile(it.id) == chosen]
    log.info("%s: %d granules on %s (%s)", sensor, len(granules), chosen,
             ", ".join(sorted(plats)))
    if sensor == "modis":
        qa_dtypes = {"state_1km": "uint16", "qc_500m": "uint32"}
        product = "MOD09GA/MYD09GA C6.1"
    else:
        qa_dtypes = {q: "uint8" for q in VIIRS_QA}
        product = "VNP09GA/VJ109GA C2"
    ds = assemble(
        granules, lambda g: read_gridded(g, ctx), grid=out, ax=ax, ay=ay,
        bands=bands, wl=[wl_tab[b] for b in bands], qa_dtypes=qa_dtypes,
        aoi=geom,
        attrs=dict(sensor=sensor, product=product, source=source,
                   tile=chosen, mask_flags=",".join(mask),
                   resampling="none (native grid)" if not reproj else resampling,
                   obs_unc_model="sqrt(0.005**2 + (0.05*rho)**2)",
                   time_note=("nominal overpass (local solar time "
                              + ", ".join(f"{p} {plats[p][2]:g} h"
                                          for p in plats)
                              + "); pixels of one day can come from "
                              "different orbits")))
    return ds
