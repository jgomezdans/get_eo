"""``open_coarse``: daily MODIS, VIIRS and OLCI surface reflectance."""

from __future__ import annotations

import logging

from get_eo._aoi import resolve_aoi
from get_eo._env import check_earthdata_login
from get_eo._schema import validate_obs_dataset

log = logging.getLogger(__name__)

COARSE_SENSORS = ("modis", "viirs", "olci")
_ALIASES = {"modis": "modis", "mod09ga": "modis", "viirs": "viirs",
            "vnp09ga": "viirs", "olci": "olci", "s3": "olci",
            "sentinel3": "olci", "sentinel-3": "olci", "syn": "olci"}


def _per_sensor(value, sensor):
    """``value`` itself, or ``value[sensor]`` if it is a dict."""
    if isinstance(value, dict):
        return value.get(sensor)
    return value


def open_coarse(
    aoi,
    start: str,
    end: str,
    sensors=COARSE_SENSORS,
    *,
    buffer_m: float | None = None,
    crs=None,
    res: float | dict | None = None,
    resampling: str | dict | None = None,
    platforms: dict | None = None,
    bands: dict | None = None,
    mask: dict | None = None,
    min_clear: float = 0.5,
    tile: str | None = None,
    download_dir: str | None = None,
    source: str | dict | None = None,
    gee_project: str | None = None,
) -> dict:
    """Daily coarse-resolution surface reflectance over an AOI, as lazy
    Datasets.

    Parameters
    ----------
    aoi, buffer_m
        As in :func:`get_eo.open_aoi` (GeoJSON, WKT, bbox, ``(lon, lat)``
        point with ``buffer_m``, ...).
    start, end : str
        'YYYY-MM-DD', inclusive.
    sensors : iterable of {'modis', 'viirs', 'olci'}
        * ``modis``: MOD09GA (Terra) + MYD09GA (Aqua) C6.1, 7 bands, 500 m.
        * ``viirs``: VNP09GA (S-NPP) + VJ109GA (NOAA-20) C2, I1-I3 (500 m)
          and M1-M5, M7, M8, M10, M11 (1 km, replicated to 500 m).
        * ``olci``: Sentinel-3A/B SY_2_SYN surface directional reflectance,
          16 OLCI bands, 300 m swath.
    crs, res
        Output grid. By default MODIS/VIIRS stay on their native 500 m
        sinusoidal tile grid (nothing is resampled) and OLCI goes to the
        AOI's UTM zone at 300 m. Giving ``crs`` and/or ``res`` [m] puts
        every sensor on a grid in ``crs`` (default: the AOI's UTM zone)
        snapped to multiples of ``res``. ``res`` may be a dict per sensor.
    resampling : {'nearest', 'average', 'bilinear'}, optional
        Default: ``average`` when the output pixel is at least 1.5x the
        native one, else ``nearest``. Pixels are QA-masked *before*
        resampling, so an averaged cell is the mean of its clear pixels.
        Swath (OLCI) supports 'nearest' and 'average' only.
    platforms : dict, optional
        e.g. ``{'modis': ['terra'], 'viirs': ['snpp', 'noaa20'],
        'olci': ['sentinel-3a']}``. Default: all.
    bands : dict, optional
        Band subsets per sensor, e.g. ``{'modis': ['B01', 'B02']}``.
    mask : dict, optional
        QA tests to apply per sensor (default in parentheses):

        * modis: cloud, shadow, cirrus, adjacent, snow, aerosol,
          not_produced (all); also water, fire.
        * viirs: cloud, shadow, cirrus, adjacent, snow, aerosol, night
          (all); also glint, water.
        * olci: cloud, adjacent, snow, invalid, retrieval (all); also
          glint, water. SYN has no cloud-shadow flag.

        Pass ``()`` to keep everything (``valid`` then only marks data
        present). Per-band quality (MODIS ``QC_500m`` codes, VIIRS
        bad-SDR / bad-SR bits) is always applied.
    min_clear : float
        When resampling, an output cell is valid if at least this fraction
        of the source pixels in it are clear.
    tile : str, optional
        MODIS/VIIRS sinusoidal tile ('h10v04'); default: the tile that best
        contains the AOI.
    source : str or dict, optional
        Where MODIS and VIIRS come from: ``'gee'`` (default; Earth Engine
        daily mosaics, only the AOI window is transferred; needs
        ``earthengine authenticate`` and a registered Cloud project) or
        ``'earthdata'`` (NASA LP DAAC, ``~/.netrc``; identical values, but
        MODIS granules are downloaded whole). A dict sets it per sensor,
        e.g. ``{'modis': 'gee', 'viirs': 'earthdata'}``. OLCI always comes
        from Planetary Computer.
    gee_project : str, optional
        Cloud project for ``source='gee'`` (default: ``EOF_GEE_PROJECT``,
        ``GOOGLE_CLOUD_PROJECT``, or the Earth Engine default).
    download_dir : str, optional
        Where MODIS HDF4 granules (about 95 MB per tile-day) are kept and
        reused. Default ``~/.get_eo/cache/modis`` (or ``$GET_EO_CACHE``).
        Delete it once the data are in a Zarr cache.

    Returns
    -------
    dict[str, xr.Dataset]
        One lazy Dataset per sensor that has data: ``obs``, ``obs_unc``,
        ``valid``, raw QA layers, ``sza, saa, vza, vaa, raa`` and
        ``inside_aoi``, with ``time``, ``platform`` and ``item_id``
        coordinates. Nothing is read until ``.compute()``; each granule is
        read once per compute, so write to :func:`get_eo.to_zarr_cache`
        before repeated use.

    Notes
    -----
    * Credentials: MODIS and VIIRS need Earth Engine by default, or NASA
      Earthdata (``~/.netrc``) with ``source='earthdata'``; OLCI comes
      from Planetary Computer, no account.
    * MODIS/VIIRS ``time`` is a nominal overpass time (Terra 10:30, others
      13:30 local solar time at the AOI). The daily L2G files keep, per
      pixel, the best observation of the day, so pixels can come from
      different orbits; the angles are per pixel and are always exact.
    """
    want = []
    for s in sensors:
        k = _ALIASES.get(str(s).lower())
        if k is None:
            raise ValueError(f"Unknown sensor {s!r}; supported: "
                             f"{', '.join(COARSE_SENSORS)}")
        if k not in want:
            want.append(k)
    geom = resolve_aoi(aoi, buffer_m)
    log.info("open_coarse: %s, %s..%s, AOI centre (%.4f, %.4f)",
             "+".join(want), start, end, geom.centroid.x, geom.centroid.y)
    src = {s: (_per_sensor(source, s) or "gee") for s in want
           if s != "olci"}
    if "earthdata" in src.values():
        check_earthdata_login()

    out = {}
    for s in want:
        kw = dict(platforms=_per_sensor(platforms, s),
                  bands=_per_sensor(bands, s),
                  mask=mask.get(s) if isinstance(mask, dict) else None,
                  crs=crs, res=_per_sensor(res, s),
                  resampling=_per_sensor(resampling, s), min_clear=min_clear)
        try:
            if s == "olci":
                from get_eo._olci import open_olci
                ds = open_olci(geom, start, end, **kw)
            else:
                from get_eo._modis import open_gridded
                ds = open_gridded(s, geom, start, end, tile=tile,
                                  download_dir=download_dir, source=src[s],
                                  gee_project=gee_project, **kw)
        except LookupError as err:
            log.warning("%s: %s", s, err)
            continue
        validate_obs_dataset(ds)
        out[s] = ds
    if not out:
        raise LookupError(f"No {', '.join(want)} data over the AOI between "
                          f"{start} and {end}")
    log.info("open_coarse: returning %s (lazy)",
             ", ".join(f"{k} {dict(v.sizes)}" for k, v in out.items()))
    return out
