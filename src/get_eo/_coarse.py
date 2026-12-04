"""Daily coarse-resolution surface reflectance: MODIS, VIIRS and OLCI.

The sensors share one pipeline: search, then one lazy task per granule
that reads the AOI window, applies the QA masks and (optionally) puts the
result on an output grid. The granule tasks are stitched into the same
Dataset layout as :func:`get_eo.open_aoi` produces for Sentinel-2:

``obs`` (time, band, y, x)
    Surface reflectance, float32, NaN where masked.
``obs_unc``
    1-sigma uncertainty (OLCI: the SYN product's own error estimate;
    MODIS/VIIRS: ``sqrt(0.005^2 + (0.05 rho)^2)``, the MOD09 accuracy spec).
``valid`` (time, y, x)
    Pixel passed the QA tests in ``mask``.
QA layers (time, y, x)
    The raw bit fields (``state_1km``/``qc_500m``, ``qf1``..``qf7``,
    ``cloud_flags``/``olc_flags``/``syn_flags``).
``sza, saa, vza, vaa, raa`` (time, ay, ax)
    Per-pixel geometry [deg]. Azimuths are clockwise from north, ``vaa``
    the direction of the sensor seen from the pixel. ``raa`` is
    ``|vaa - saa|`` folded to [0, 180]: 0 is backscatter (sensor on the
    sun's side, hot spot), 180 forward scatter.
``inside_aoi`` (y, x)
    Fraction of each pixel inside the AOI polygon.

Grids
-----
MODIS and VIIRS are read on their native 500 m sinusoidal tile grid (no
resampling) unless ``crs``/``res`` are given. 1 km layers (MODIS
``state_1km``, VIIRS M bands and QF layers) are pixel-replicated 2 x 2 onto
the 500 m grid, and the angles stay on the 1 km grid (``ax``, ``ay``).

OLCI SYN is a swath product, so it is always resampled, by default onto the
UTM zone of the AOI at 300 m.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass, field

import dask
import dask.array as da
import numpy as np
import xarray as xr
from affine import Affine
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.warp import reproject
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry

from get_eo._geometry import fill_nearest
from get_eo._grid import Bounds, aoi_mask, aoi_to_crs
from get_eo._soil import snap_bounds, utm_crs_for

log = logging.getLogger(__name__)

# MODIS / VIIRS global sinusoidal grid
SINU = CRS.from_proj4(
    "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs")
SINU_X0 = -20015109.355798
SINU_Y0 = 10007554.677899
SINU_TILE = 1111950.519667       # tile size [m]


def sinu_tile_of(x: float, y: float) -> tuple[int, int]:
    """(h, v) of the sinusoidal tile containing (x, y) [m]."""
    return (int(math.floor((x - SINU_X0) / SINU_TILE)),
            int(math.floor((SINU_Y0 - y) / SINU_TILE)))


def sinu_tile_origin(h: int, v: int) -> tuple[float, float]:
    """Upper-left corner of tile (h, v) [m]."""
    return SINU_X0 + h * SINU_TILE, SINU_Y0 - v * SINU_TILE


def default_cache_dir() -> str:
    return os.environ.get("GET_EO_CACHE",
                          os.path.expanduser("~/.get_eo/cache"))


# ---------------------------------------------------------------------------
# Output grids
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OutGrid:
    """A north-up output grid: ``bounds`` in ``crs`` at ``res`` [m]."""
    crs: CRS
    bounds: Bounds
    res: float

    @property
    def shape(self) -> tuple[int, int]:
        b = self.bounds
        return (int(round((b.ymax - b.ymin) / self.res)),
                int(round((b.xmax - b.xmin) / self.res)))

    @property
    def transform(self) -> Affine:
        return Affine(self.res, 0, self.bounds.xmin, 0, -self.res,
                      self.bounds.ymax)

    def coords(self):
        return self.bounds.coords(self.res)

    def centres_xy(self):
        x, y = self.coords()
        return np.meshgrid(x, y)


def target_grid(aoi: BaseGeometry, crs=None, res: float = 300.0) -> OutGrid:
    """Grid over the AOI in ``crs`` (default: its UTM zone), snapped
    outwards to multiples of ``res``."""
    if crs is None:
        c = aoi.centroid
        crs = utm_crs_for(c.x, c.y)
    crs = CRS.from_user_input(crs)
    g = aoi_to_crs(aoi, crs)
    return OutGrid(crs, snap_bounds(*g.bounds, res), float(res))


def grid_footprint(grid: OutGrid) -> BaseGeometry:
    """The output grid's extent as an EPSG:4326 polygon (densified)."""
    b = grid.bounds
    poly = box(b.xmin, b.ymin, b.xmax, b.ymax).segmentize(
        max(b.xmax - b.xmin, b.ymax - b.ymin) / 16)
    t = Transformer.from_crs(grid.crs, 4326, always_xy=True)
    from shapely.ops import transform
    return transform(t.transform, poly)


# ---------------------------------------------------------------------------
# Resampling: gridded (rasterio) and swath (nearest / bin average)
# ---------------------------------------------------------------------------

def _resampling(name: str) -> Resampling:
    return getattr(Resampling, name)


def warp(a: np.ndarray, src_transform, src_crs, dst: OutGrid,
         resampling: str = "nearest", fill=np.nan) -> np.ndarray:
    """Reproject a 2-D or 3-D (layer, y, x) array onto ``dst``.

    Floats use NaN as nodata. Integer (QA) arrays are always nearest
    neighbour with ``fill`` outside the source.
    """
    is_int = np.issubdtype(a.dtype, np.integer) or a.dtype == bool
    if a.dtype == bool:
        a = a.astype("uint8")
    src = a if a.ndim == 3 else a[None]
    ny, nx = dst.shape
    if is_int:
        out = np.full((src.shape[0], ny, nx), fill, dtype=src.dtype)
        nod = fill
        rs = Resampling.nearest
    else:
        src = src.astype("float32", copy=False)
        out = np.full((src.shape[0], ny, nx), np.nan, dtype="float32")
        nod = np.nan
        rs = _resampling(resampling)
    for i in range(src.shape[0]):
        reproject(src[i], out[i], src_transform=src_transform,
                  src_crs=src_crs, dst_transform=dst.transform,
                  dst_crs=dst.crs, src_nodata=nod, dst_nodata=nod,
                  resampling=rs)
    return out if a.ndim == 3 else out[0]


def warp_angles(ang: dict, src_transform, src_crs, dst: OutGrid) -> dict:
    """Bilinear reprojection of angle grids (azimuths through sin/cos)."""
    out = {}
    for k, v in ang.items():
        v = fill_nearest(np.asarray(v, "float64"))
        if k in ("saa", "vaa"):
            r = np.radians(v)
            s = warp(np.sin(r), src_transform, src_crs, dst, "bilinear")
            c = warp(np.cos(r), src_transform, src_crs, dst, "bilinear")
            out[k] = wrap360(np.degrees(np.arctan2(s, c)))
        else:
            out[k] = warp(v, src_transform, src_crs, dst, "bilinear")
        out[k] = fill_nearest(out[k].astype("float32"))
    return out


@dataclass
class SwathMap:
    """Precomputed mapping of swath pixels onto an output grid.

    ``method='nearest'``: each output cell takes the nearest swath pixel
    within ``max_dist``. ``'average'``: each output cell is the mean of the
    swath pixels whose centres fall in it.
    """
    grid: OutGrid
    method: str
    idx: np.ndarray = field(repr=False)      # nearest: flat swath index per cell (-1 none)
    cell: np.ndarray = field(repr=False)     # average: cell index per swath pixel (-1 out)

    @classmethod
    def build(cls, lon, lat, grid: OutGrid, method: str = "nearest",
              native_res: float = 300.0):
        t = Transformer.from_crs(4326, grid.crs, always_xy=True)
        ok = np.isfinite(lon) & np.isfinite(lat)
        x = np.full(lon.shape, np.nan)
        y = np.full(lon.shape, np.nan)
        x[ok], y[ok] = t.transform(lon[ok], lat[ok])
        ny, nx = grid.shape
        b = grid.bounds
        if method == "nearest":
            from scipy.spatial import cKDTree
            good = np.flatnonzero(np.isfinite(x.ravel()))
            tree = cKDTree(np.c_[x.ravel()[good], y.ravel()[good]])
            gx, gy = grid.centres_xy()
            d, j = tree.query(np.c_[gx.ravel(), gy.ravel()],
                              distance_upper_bound=1.5 * max(grid.res, native_res))
            idx = np.where(np.isfinite(d), good[np.minimum(j, good.size - 1)], -1)
            return cls(grid, method, idx.reshape(ny, nx), np.empty(0, int))
        if method == "average":
            col = np.floor((x - b.xmin) / grid.res)
            row = np.floor((b.ymax - y) / grid.res)
            inside = (np.isfinite(col) & (col >= 0) & (col < nx)
                      & (row >= 0) & (row < ny))
            cell = np.where(inside, row * nx + col, -1).astype("int64")
            return cls(grid, method, np.empty((0, 0), int), cell.ravel())
        raise ValueError("swath resampling must be 'nearest' or 'average'")

    def apply(self, a: np.ndarray, fill=np.nan) -> np.ndarray:
        """Resample a 2-D swath array (float: NaN-aware mean for 'average';
        integer/bool: nearest, or bitwise OR of the cell for 'average')."""
        ny, nx = self.grid.shape
        flat = np.asarray(a).ravel()
        is_int = np.issubdtype(flat.dtype, np.integer) or flat.dtype == bool
        if is_int and not np.isfinite(fill):
            fill = 0
        if self.method == "nearest":
            ok = self.idx >= 0
            if is_int:
                out = np.full((ny, nx), fill, dtype=flat.dtype)
            else:
                out = np.full((ny, nx), np.nan, dtype="float32")
            out[ok] = flat[self.idx[ok]]
            return out
        keep = self.cell >= 0
        c = self.cell[keep]
        v = flat[keep]
        if is_int:
            out = np.zeros(ny * nx, dtype=flat.dtype)
            np.bitwise_or.at(out, c, v)
            have = np.bincount(c, minlength=ny * nx) > 0
            out[~have] = fill
            return out.reshape(ny, nx)
        fin = np.isfinite(v)
        s = np.bincount(c[fin], weights=v[fin], minlength=ny * nx)
        n = np.bincount(c[fin], minlength=ny * nx)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = np.where(n > 0, s / np.maximum(n, 1), np.nan)
        return out.reshape(ny, nx).astype("float32")

    def fraction(self, m: np.ndarray) -> np.ndarray:
        """Fraction of swath pixels in each cell where ``m`` is True
        (0/1 for 'nearest'; NaN where no swath pixel)."""
        return self.apply(np.where(np.asarray(m, bool), 1.0, 0.0)
                          .astype("float32"))


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def wrap360(a):
    """Angles into [0, 360) (``np.mod`` can return 360.0 for -1e-14)."""
    a = np.mod(a, 360.0)
    return np.where(a >= 360.0, 0.0, a)


def relative_azimuth(saa, vaa):
    """|vaa - saa| folded to [0, 180] degrees."""
    d = np.mod(np.asarray(vaa) - np.asarray(saa), 360.0)
    return np.where(d > 180.0, 360.0 - d, d).astype("float32")


def nominal_time(day: np.datetime64, lon: float, local_hour: float):
    """UTC time at which local mean solar time is ``local_hour`` on ``day``
    at longitude ``lon``."""
    hours = local_hour - lon / 15.0
    return (np.datetime64(day, "D").astype("datetime64[ns]")
            + np.timedelta64(int(round(hours * 3600e9)), "ns"))


# ---------------------------------------------------------------------------
# Dataset assembly
# ---------------------------------------------------------------------------

ANGLES = ("sza", "saa", "vza", "vaa")


@dataclass
class Granule:
    """What the search returns for one time step."""
    id: str
    time: np.datetime64
    platform: str
    ref: object                 # sensor-specific (hrefs, STAC item, ...)


def assemble(granules: list[Granule], read, *, grid: OutGrid, ax, ay,
             bands, wl, qa_dtypes: dict, aoi, attrs: dict) -> xr.Dataset:
    """Stack the lazy per-granule reads into one Dataset.

    ``read(granule)`` must return a dict with ``obs`` (band, y, x) float32,
    ``obs_unc`` (same), ``valid`` (y, x) bool, ``qa`` {name: (y, x)} and the
    angle grids ``sza/saa/vza/vaa`` on (ay, ax).
    """
    granules = sorted(granules, key=lambda g: g.time)
    ny, nx = grid.shape
    nb, nay, nax = len(bands), len(ay), len(ax)
    obs, unc, valid, ang = [], [], [], {k: [] for k in ANGLES + ("raa",)}
    qa = {k: [] for k in qa_dtypes}
    for g in granules:
        d = dask.delayed(read)(g)
        obs.append(da.from_delayed(d["obs"], (nb, ny, nx), "float32"))
        unc.append(da.from_delayed(d["obs_unc"], (nb, ny, nx), "float32"))
        valid.append(da.from_delayed(d["valid"], (ny, nx), bool))
        for k, dt in qa_dtypes.items():
            qa[k].append(da.from_delayed(d["qa"][k], (ny, nx), dt))
        for k in ANGLES:
            ang[k].append(da.from_delayed(d[k], (nay, nax), "float32"))
        ang["raa"].append(da.from_delayed(
            dask.delayed(relative_azimuth)(d["saa"], d["vaa"]),
            (nay, nax), "float32"))

    x, y = grid.coords()
    dv = dict(
        obs=(("time", "band", "y", "x"), da.stack(obs)),
        obs_unc=(("time", "band", "y", "x"), da.stack(unc)),
        valid=(("time", "y", "x"), da.stack(valid)),
        inside_aoi=(("y", "x"), aoi_mask(aoi, grid.bounds, grid.crs, grid.res)),
    )
    for k in qa:
        dv[k] = (("time", "y", "x"), da.stack(qa[k]))
    for k in ang:
        dv[k] = (("time", "ay", "ax"), da.stack(ang[k]))
    ds = xr.Dataset(
        dv,
        coords=dict(
            time=np.array([g.time for g in granules], "datetime64[ns]"),
            band=list(bands), x=x, y=y, ax=np.asarray(ax), ay=np.asarray(ay),
            wl_centre=("band", np.asarray(wl, "float32")),
            platform=("time", [g.platform for g in granules]),
            item_id=("time", [g.id for g in granules]),
        ),
        attrs=dict(obs_kind="reflectance", units="1", resolution_m=grid.res,
                   **attrs),
    )
    ds["raa"].attrs["description"] = (
        "|vaa - saa| folded to [0, 180]; 0 = backscatter (hot spot side)")
    ds["vaa"].attrs["description"] = "azimuth of the sensor seen from the pixel"
    return ds.rio.write_crs(grid.crs)
