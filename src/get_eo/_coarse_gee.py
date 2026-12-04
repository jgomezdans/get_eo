"""MODIS and VIIRS daily surface reflectance from Google Earth Engine.

Earth Engine holds MOD09GA/MYD09GA and VNP09GA/VJ109GA as daily *global*
mosaics on the same sinusoidal grid as the NASA tiles (``SR-ORG:6974``,
origin (-20015109.354, 10007554.677), 463.3 / 926.6 m). Each granule read
uses ``ee.data.computePixels`` calls for exactly the native window, so
nothing is resampled on the server and only the AOI is transferred. The values are turned back into the stored DNs, so the QA
decoding and masking are those of the Earthdata path.

Needs ``pip install 'get_eo[gee]'``, ``earthengine authenticate`` and a
registered Cloud project (``gee_project=``, ``EOF_GEE_PROJECT`` or
``GOOGLE_CLOUD_PROJECT``).
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta, timezone

import numpy as np
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry

from get_eo._grid import Bounds

log = logging.getLogger(__name__)

GEE_COLLECTIONS = {"terra": "MODIS/061/MOD09GA", "aqua": "MODIS/061/MYD09GA",
                   "snpp": "NASA/VIIRS/002/VNP09GA",
                   "noaa20": "NASA/VIIRS/002/VJ109GA"}
GEE_SINU = "SR-ORG:6974"
_MAX_PIXEL_BYTES = 48 * 1024**2

# Fill values, as in the HDF files, for masked GEE pixels
_FILL_REFL = -28672
_FILL_ANGLE = -32768
_ANGLES = {"sza": "SolarZenith", "saa": "SolarAzimuth",
           "vza": "SensorZenith", "vaa": "SensorAzimuth"}


def search_gee(aoi: BaseGeometry, start: str, end: str, platforms,
               project: str | None = None, collections: dict | None = None,
               ) -> list[tuple[str, str, int]]:
    """``[(platform, image_id, time_start_ms), ...]`` of the images dated
    in [start, end]; ``collections`` maps platform -> collection
    (default :data:`GEE_COLLECTIONS`)."""
    from get_eo._gee import init_ee
    ee = init_ee(project, need_xee=False)
    d1 = (datetime.strptime(end, "%Y-%m-%d") + timedelta(days=1)
          ).strftime("%Y-%m-%d")
    out = []
    for plat in platforms:
        coll = (collections or GEE_COLLECTIONS)[plat]
        t0 = time.perf_counter()
        ic = (ee.ImageCollection(coll).filterDate(start, d1)
              .filterBounds(ee.Geometry(mapping(aoi))))
        ids, ts = ee.List([ic.aggregate_array("system:id"),
                           ic.aggregate_array("system:time_start")]).getInfo()
        log.info("GEE %s: %d images (%s..%s) in %.1fs", coll, len(ids),
                 start, end, time.perf_counter() - t0)
        out += [(plat, i, t) for i, t in zip(ids, ts)]
    return out


def image_date(time_start_ms: int) -> np.datetime64:
    d = datetime.fromtimestamp(time_start_ms / 1000, tz=timezone.utc)
    return np.datetime64(d.strftime("%Y-%m-%d"))


def _pixels(ee, image, names: list[str], b: Bounds, res: float) -> dict:
    """``{band: 2-D float64 array}`` for ``names`` over ``b`` at ``res``."""
    nx = int(round((b.xmax - b.xmin) / res))
    ny = int(round((b.ymax - b.ymin) / res))
    # Earth Engine limits the uncompressed response to 48 MiB and each
    # dimension to 32K pixels. Earth Engine counts a mask byte in addition
    # to the eight float64 bytes per band, including for unmasked images.
    max_pixels = _MAX_PIXEL_BYTES // (9 * len(names))
    max_side = 32_768
    expression = image.select(names).toDouble()
    if nx <= max_side and ny <= max_side and nx * ny <= max_pixels:
        return _pixel_window(ee, expression, names, nx, ny, b.xmin, b.ymax, res)

    width = min(nx, max_side, max_pixels)
    height = min(ny, max_side, max_pixels // width)
    out = {n: np.empty((ny, nx), dtype="float64") for n in names}
    for row in range(0, ny, height):
        for col in range(0, nx, width):
            nr, nc = min(height, ny - row), min(width, nx - col)
            block = _pixel_window(ee, expression, names, nc, nr,
                                  b.xmin + col * res, b.ymax - row * res, res)
            for n in names:
                out[n][row:row + nr, col:col + nc] = block[n]
    return out


def _pixel_window(ee, expression, names, nx, ny, x0, y0, res):
    req = {
        "expression": expression,
        "fileFormat": "NUMPY_NDARRAY",
        "grid": {"dimensions": {"width": nx, "height": ny},
                 "affineTransform": {"scaleX": res, "shearX": 0,
                                     "translateX": x0, "shearY": 0,
                                     "scaleY": -res, "translateY": y0},
                 "crsCode": GEE_SINU},
    }
    for k in range(4):
        try:
            a = ee.data.computePixels(req)
            break
        except Exception as err:             # quota / transient
            if k == 3:
                raise
            log.warning("computePixels failed (%s); retrying", err)
            time.sleep(2.0 * (k + 1))
    return {n: np.asarray(a[n], "float64") for n in names}


def read_gee_raw(image_id: str, sensor: str, native: Bounds, bands,
                 res500: float, res1k: float, project: str | None = None):
    """Raw DN layers ``(r500, r1k)`` as the Earthdata readers return them."""
    from get_eo._gee import init_ee
    ee = init_ee(project, need_xee=False)
    img = ee.Image(image_id)
    if sensor == "modis":
        n5 = [f"sur_refl_b{b[1:]}" for b in bands] + ["QC_500m"]
        n1 = ["state_1km"] + list(_ANGLES.values())
        fill = {**{n: _FILL_REFL for n in n5[:-1]}, "QC_500m": 0,
                "state_1km": 65535, **{n: _FILL_ANGLE for n in _ANGLES.values()}}
        img = img.select(n5 + n1).unmask(
            ee.Image.constant([fill[n] for n in n5 + n1])
                         .rename(n5 + n1).toDouble())
        p5 = _pixels(ee, img, n5, native, res500)
        p1 = _pixels(ee, img, n1, native, res1k)
        r500 = {b: p5[f"sur_refl_b{b[1:]}"].astype("int16") for b in bands}
        # all-zero QC where masked: 'ideal', but obs is fill there anyway
        r500["qc_500m"] = p5["QC_500m"].astype("uint32")
        r1k = {"state_1km": p1["state_1km"].astype("uint16")}
        r1k.update({k: p1[v].astype("int16") for k, v in _ANGLES.items()})
        return r500, r1k

    # VIIRS: GEE stores scaled values (reflectance, degrees); back to DN
    i_b = [b for b in bands if b.startswith("I")]
    m_b = [b for b in bands if not b.startswith("I")]
    qf = [f"QF{i}" for i in range(1, 8)]
    n1 = m_b + qf + list(_ANGLES.values())
    fill = {**{b: _FILL_REFL * 1e-4 for b in i_b + m_b}, **{q: 0 for q in qf},
            **{n: _FILL_ANGLE * 0.01 for n in _ANGLES.values()}}
    names = i_b + n1
    img = img.select(names).unmask(
        ee.Image.constant([fill[n] for n in names]).rename(names).toDouble())
    p5 = _pixels(ee, img, i_b, native, res500) if i_b else {}
    p1 = _pixels(ee, img, n1, native, res1k)
    r500 = {b: np.round(p5[b] / 1e-4).astype("int16") for b in i_b}
    r1k = {b: np.round(p1[b] / 1e-4).astype("int16") for b in m_b}
    r1k.update({f"qf{q[2:]}": p1[q].astype("uint8") for q in qf})
    r1k.update({k: np.round(p1[v] / 0.01).astype("int16")
                for k, v in _ANGLES.items()})
    return r500, r1k
