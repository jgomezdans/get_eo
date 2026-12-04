# get_eo

Earth-observation and driver data as `xarray`, for crop growth models and
data assimilation. Point at an AOI and a period; get lazy Sentinel-2 and
ECOSTRESS observations on their native tile grid, daily MODIS, VIIRS and
OLCI surface reflectance, MODIS land products (LAI/FAPAR, albedo, burned
area, ...), plus hourly ERA5
meteorology and SoilGrids soils, all with consistent names, units and
metadata.

```python
import get_eo as geo

SITE = (-96.4701, 41.1649)                      # (lon, lat); or a GeoJSON path, WKT, bbox, ...
obs  = geo.open_aoi(SITE, "2020-01-01", "2020-12-31", buffer_m=1500)
met  = geo.open_era5(SITE, "2020-07-01", "2020-07-01")      # hourly
soil = geo.open_soilgrids(SITE, buffer_m=1500)               # 6 depths, 250 m
dem  = geo.open_dem(SITE, buffer_m=1500)                     # elevation, slope, aspect, 30 m

s2, eco = obs["s2"], obs["ecostress"]           # dask-backed, nothing downloaded yet
```

A worked site-year (US-Ne2, 2020) is in [`examples/`](examples/README.md).

## Install

```bash
pip install .                 # Python >= 3.12
pip install ".[gee]"          # Earth Engine: Sentinel-2 and ERA5-Land (adds xee)
pip install ".[cdse]"         # Copernicus Data Space Sentinel-2 (adds boto3)
pip install ".[cds]"          # unmodified ERA5 from the Climate Data Store
pip install ".[all]"
```

A conda-forge environment is the easiest way to get a consistent GDAL stack
for `rasterio`.

## What it returns

### `open_aoi(aoi, start, end, sensors=("s2", "ecostress"), source="aws", ...)`

A dict of lazy `xr.Dataset`s: `s2` (L2A surface reflectance, 10 bands, 10 m),
`ecostress` (L1CT TOA radiance, TIR bands 2/4/5, 70 m) and `ecostress_lste`
(L2T land surface temperature).

* **One MGRS tile per call**, chosen as the tile that best contains the AOI
  or set with `tile="14TQL"`. Nothing is reprojected on read, so radiometry
  is untouched. The window is snapped outwards to 140 m so one ECOSTRESS
  70 m cell is exactly 7 x 7 Sentinel-2 pixels (`geo.aggregate_to`).
* **Variables**: `obs`, `obs_unc` (parametric uncertainty), `valid` (SCL
  mask), `scl`, coarse-grid `sza/saa/vza/vaa` (azimuths clockwise from true
  north), and `inside_aoi` (fraction of each pixel inside the polygon).
  The full schema is in [`docs/reframe.md`](docs/reframe.md) and enforced by
  `geo.validate_obs_dataset`.
* **Sentinel-2 `source=`**

  | `source=` | Reads | Needs |
  |-----------|-------|-------|
  | `aws` (default) | Earth Search COGs | nothing |
  | `planetary` | Planetary Computer COGs | nothing (SAS tokens fetched) |
  | `cdse` | Copernicus Data Space JP2s over S3 | `CDSE_S3_ACCESS_KEY` / `CDSE_S3_SECRET_KEY`, `[cdse]` |
  | `gee` | `S2_SR_HARMONIZED` via xee, on the same tile grid | `[gee]`, `earthengine authenticate`, `gee_project=` |

  All four give the same variables, grid and reflectance scale (GEE
  carries one mean sun/view angle per image rather than a grid).
* **ECOSTRESS** always comes from NASA Earthdata and needs
  `machine urs.earthdata.nasa.gov login ... password ...` in `~/.netrc`.

### `open_era5(aoi, start, end, *, model=None, source=None)`

ARCO, Earth Engine and CDS return the same set of hourly fields by default.
The output includes `t_air` (°C), `rh` (0–1), `wind_speed` (m/s),
`solar_radiation` and `LW_IN` (W/m²), `precipitation` (mm), `p_atm` (Pa),
and `co2_ppm` (a configurable constant, 400 ppm by default). It also includes
`t_soil_1..4` (°C) and `swc_1..4` (m³/m³) for layers 0–7, 7–28, 28–100
and 100–289 cm below the surface.

| Source | Model | Access |
|--------|-------|--------|
| `arco` | `era5`, 0.25° | Default for ERA5. [Google's public ARCO ERA5 Zarr store](https://github.com/google-research/arco-era5#025-pressure-and-surface-level-data) requires no account. |
| `gee` | `era5_land`, 0.1° | Default for ERA5-Land. Install `[gee]` and configure [Earth Engine](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY). |
| `cds` | `era5` or `era5_land` | Install `[cds]`, configure `~/.cdsapirc`, and accept the dataset licence. CDS uses [gridded ERA5](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels) for soil fields and the [ERA5-Land point time series](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land-timeseries) for ERA5-Land. |
| `openmeteo` | `era5` or `era5_land` | Explicit limited option. [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) returns elevation-adjusted and rounded values, with soil fields available on request and no `LW_IN`. |

```python
era5 = geo.open_era5(SITE, "2020-07-01", "2020-07-01", model="era5")
land = geo.open_era5(SITE, "2020-07-01", "2020-07-01", model="era5_land")
land_cds = geo.open_era5(SITE, "2020-07-01", "2020-07-01",
                        model="era5_land", source="cds")
geo.to_zarr_cache(land_cds, "era5_land.zarr")
```

Dataset attributes record `model`, `source`, `dataset` and
`grid_resolution_degrees`. These attributes are saved in the Zarr metadata.
Timestamps are UTC. Radiation is averaged and precipitation summed over the
hour ending at the timestamp. Pass `soil_temp=False`, `soil_moisture=False`
or `longwave=False` to omit the corresponding fields.

ARCO uses global chunks for each field and hour, so point requests can
transfer substantial data over long date ranges. Its `stable_through`
attribute identifies the most recent date covered by the finalized ERA5
release. Later dates can use preliminary ERA5T.

### `open_soilgrids(aoi, properties=..., depths=..., stats=("mean",))`

SoilGrids 2.0 at 250 m: clay, sand, silt, bdod, cfvo, soc, nitrogen, phh2o,
cec, ocd at 0-5, 5-15, 15-30, 30-60, 60-100 and 100-200 cm, in conventional
units, on a UTM grid aligned to multiples of 250 m (nearest neighbour).
Quantiles and uncertainty via `stats`. Small, so loaded eagerly.

### `open_dem(aoi, source="aws", res=30)`

Copernicus GLO-30 elevation (m), plus `slope` and `aspect` (degrees; aspect
is the direction the slope faces, clockwise from north) on a UTM grid
aligned to multiples of `res`, bilinear. `source="aws"` reads the public
COGs (no account); `source="gee"` uses `COPERNICUS/DEM/GLO30_2024_1`. The
two agree to a few centimetres. Use `elevation` to correct ERA5 temperature
and pressure from the grid cell to the field.

### `open_coarse(aoi, start, end, sensors=("modis", "viirs", "olci"), ...)`

Daily coarse-resolution surface reflectance, as lazy Datasets with the same
layout as `s2`. Each Dataset contains `obs`, `obs_unc`, `valid`, the raw QA
layers, per-pixel `sza/saa/vza/vaa` and `raa`, and `inside_aoi`. The
`time`, `platform` and `item_id` coordinates identify each observation.

```python
daily = geo.open_coarse(SITE, "2020-07-01", "2020-07-31", buffer_m=5000)
daily = geo.open_coarse(SITE, "2020-07-01", "2020-07-31", buffer_m=5000,
                        res=500)                # all three on one UTM 500 m grid
```

| Sensor | Product | Platforms | Bands | From |
|--------|---------|-----------|-------|------|
| `modis` | MOD09GA / MYD09GA C6.1 | `terra`, `aqua` | B01-B07, 500 m | Earth Engine (default) or NASA Earthdata (`~/.netrc`) |
| `viirs` | VNP09GA / VJ109GA C2 | `snpp`, `noaa20` | I1-I3 500 m; M1-M5, M7, M8, M10, M11 1 km | Earth Engine (default) or NASA Earthdata (`~/.netrc`) |
| `olci` | Sentinel-3 SY_2_SYN (OLCI SDR) | `sentinel-3a`, `sentinel-3b` | 16 Oa bands, 300 m swath | Planetary Computer (no account) |

* **`source=`** (MODIS, VIIRS): `gee` (default) or `earthdata`, or a dict
  per sensor. Use `earthdata` if you have no Earth Engine Cloud project. Earth Engine serves the same
  collections as daily global mosaics on the same sinusoidal grid. Each
  day's AOI window is fetched with `computePixels` on the native grid. On
  US-Ne2 (July 2020) the output matched Earthdata bit for bit: every
  reflectance, angle and QA bit. It is also much cheaper: a month of
  Terra+Aqua took 18 s, where Earthdata downloads about 6 GB of HDF4.
  Pass `gee_project=` if Earth Engine has no default project.
* **Grids.** MODIS and VIIRS stay on their native 500 m sinusoidal tile
  grid by default, with no resampling. 1 km layers are replicated 2 x 2 and
  the angles keep their 1 km grid (`ay`, `ax`). OLCI is a swath product,
  so it is always resampled, by default to the AOI's UTM zone at 300 m.
  Pass `crs=` and/or `res=` to put every sensor on one grid snapped to
  multiples of `res`. `resampling=` defaults to `average` when the output
  pixel is at least 1.5x the native pixel, and to `nearest` otherwise.
* **QA.** Masked pixels are NaN in `obs`. `valid` holds the pixel test, and
  the raw bits are kept (`state_1km`/`qc_500m`, `qf1`..`qf7`,
  `cloud_flags`/`olc_flags`/`syn_flags`). Pixels are masked *before*
  resampling. After resampling, a cell is valid when at least `min_clear`
  (0.5) of its source pixels are clear. The default tests remove clouds,
  cloud shadow, cirrus, cloud-adjacent pixels, snow/ice, high aerosol, and
  failed or out-of-range retrievals. Choose tests per sensor with
  `mask={"modis": ("cloud", "shadow"), ...}`. `water`, `glint` and `fire`
  are available but off by default. Per-band quality (MODIS `QC_500m`,
  VIIRS bad-SDR/SR bits) is always applied. SYN has no cloud-shadow flag.
* **Angles.** Azimuths are clockwise from north. `vaa` is the direction of
  the sensor seen from the pixel. `raa = |vaa - saa|` is folded to
  [0, 180]: 0 means backscatter (hot-spot side) and 180 means forward
  scatter.
* **Time.** MODIS/VIIRS daily L2G files keep the best observation of the
  day for each pixel, so `time` is a nominal overpass: 10:30 local solar
  time for Terra and 13:30 for the others. The per-pixel angles are exact.
  OLCI `time` is the granule centre.
* **Uncertainty.** `sqrt(0.005^2 + (0.05 rho)^2)` (the MOD09 accuracy
  specification) for MODIS and VIIRS. For OLCI the SYN `SDR_err` is used
  where it lies within its valid range. In the files checked (2020 and
  2026) it does not, so OLCI falls back to the same model.
* **Transfer (Earthdata).** MODIS HDF4 cannot be read remotely. Each tile-day
  (about 95 MB) is downloaded once at compute time into `download_dir`
  (default `~/.get_eo/cache/modis` or `$GET_EO_CACHE`). VIIRS and OLCI are
  read with HTTP range requests (a few MB per granule). Each granule is
  read once per `.compute()`, so write to `geo.to_zarr_cache` before
  repeated use.
* **Archive gaps.** Planetary Computer's SYN collection is nearly complete
  for 2019-2022 and 2026, but sparse for 2023-2025 (for example 7 to 12
  July granules over US-Ne2 against about 40 in other years).

### `open_modis_product(product, aoi, start, end, *, layers=None, quality="good", source="gee", ...)`

MODIS land products on the same sinusoidal grid, read from Earth Engine
(the default; only the AOI window is transferred) or NASA Earthdata
(`source="earthdata"`; each HDF4 tile is downloaded once, 1 to 80 MB).
Earth Engine covers the full AOI across tile boundaries and splits large
reads into smaller requests. Earthdata defaults to the tile with the best
AOI coverage. Pass `tile=` to limit either source to a specific tile.

```python
lai = geo.open_modis_product("MCD15A3H", SITE, "2020-05-01", "2020-09-30", buffer_m=1500)
alb = geo.open_modis_product("albedo", SITE, "2020-07-01", "2020-07-31",
                             buffer_m=1500, bands=["b1", "b2", "shortwave"])
fire = geo.open_modis_product("MCD64A1", (20.5, -11.5), "2020-06-01", "2020-09-30",
                              buffer_m=20000, crs="EPSG:32734", res=1000)
```

| Product | Alias | Period | Default layers |
|---------|-------|--------|----------------|
| MCD64A1 | `burned_area` | monthly | `burn_date` (day of year, 0 = unburned), `uncertainty`, `qa` |
| MCD43A3 | `albedo` | daily (16-day window) | `bsa`, `wsa`, `quality` (per band: b1-b7, vis, nir, shortwave) |
| MCD43A4 | `nbar` | daily (16-day window) | `nbar`, `quality` (b1-b7) |
| MCD43A1 | `brdf` | daily (16-day window) | `iso`, `vol`, `geo` kernel weights, `quality` |
| MCD15A3H, MOD15A2H, MYD15A2H | `lai`, `fapar` | 4-day / 8-day | `lai`, `fpar`, `lai_sd`, `fpar_sd`, `fparlai_qc` |
| MOD13A1, MYD13A1 | `ndvi` | 16-day | `ndvi`, `evi`, `pixel_reliability` (also red, nir, blue, mir, angles) |
| MOD11A1, MYD11A1 | `lst` | daily, 1 km | `lst_day`, `lst_night` [K], `qc_day`, `qc_night` (also view time/angle, emissivity) |
| MOD17A2HGF | `gpp` | 8-day | `gpp`, `psn_net`, `psn_qc` |
| MOD16A2GF | `et` | 8-day | `et`, `pet`, `et_qc` (also `le`, `ple`) |
| MCD12Q1 | `land_cover` | yearly | `lc_type1` (IGBP), `qc` (also LC_Type2-5, LC_Prop*) |

`geo.MODIS_PRODUCTS[name].outputs()` lists every layer.

* **Values and QA.** Value layers are float32 in physical units (`units`
  attribute), NaN for fill and out-of-range codes (e.g. LAI 248-254 for
  water, urban, ...). QA and class layers keep their stored integers.
  `quality="good"` (default) masks the value layers with the product's QA:
  LAI main algorithm (saturated allowed), MCD43 full or magnitude
  inversion, MOD13 reliability good/marginal, MOD11 LST error <= 2 K,
  MCD64A1 valid land data. `"best"` keeps only the top quality and
  `"all"` only removes fill.
* **Time** is the product date: the start of the composite period (MCD43:
  the centre of its 16-day window). A product is returned if its date is
  in [`start`, `end`], so MCD12Q1 needs a range that includes 1 January.
* **Grid.** Native 463 m (MOD11A1 926 m) sinusoidal by default. `crs`/`res`
  reproject as in `open_coarse`: value layers are averaged when coarsening
  by 1.5x or more, QA/class layers always use nearest neighbour.
* **Earth Engine quirk.** GEE masks MCD64A1's unburned, unmapped and water
  codes. They are restored from the `QA` layer, so `burn_date` matches the
  HDF files.

### `snap_biophys(s2, variables=...)` and `vegetation_indices(s2, indices=...)`

Derived products from the `s2` dataset, both lazy and on the same
`(time, y, x)` grid (cloud/shadow/snow pixels from `valid` are NaN):

```python
bio = geo.snap_biophys(s2)                  # lai, fapar, fcover, lai_cab, lai_cw
vi  = geo.vegetation_indices(s2)            # ndvi, ci_red_edge, gcc
```

`snap_biophys` is a port of the ESA SNAP Sentinel-2 Toolbox biophysical
processor (v2.1 neural networks; ATBD at step.esa.int). It needs bands
B03, B04, B05, B06, B07, B8A, B11, B12 (all in the default `bands`) and
the angle grids; view/sun geometry is interpolated per dask block.
Pixels outside the networks' training domain are NaN; the convex-hull
check of the Java processor is not applied. No uncertainty is produced
(attributes carry the published RMSE). NDVI uses B08 and B04.

## Notes on the data

* **Sentinel-2 on AWS** already has the -1000 DN BOA offset applied in the
  Earth Search COGs for every item, whatever `earthsearch:boa_offset_applied`
  says (checked against Planetary Computer, 2019-2025), so reflectance is
  `DN / 1e4` there and `(DN - 1000) / 1e4` on Planetary and CDSE.
* **Duplicates** (reprocessed granules) are collapsed to one item per
  acquisition and tile, keeping the latest processing.
* **Broken archive files**: an item whose granule metadata is truncated at
  the source is skipped with a warning rather than failing the request.
* **Caching**: `geo.to_zarr_cache(ds, path)` / `geo.open_cache(path)`.

## Logging

get_eo reports what it is doing at INFO level by default (searches and hit
counts, which tile was chosen, remote fetches with timings, retries). Change it with:

```python
import get_eo as geo
geo.set_verbosity("WARNING")  # quieten; or set GET_EO_LOG=WARNING
geo.set_verbosity("DEBUG")    # very noisy: every window read + GDAL HTTP tracing
```

`DEBUG` is for diagnosing network, proxy and credential problems. Signed-URL
tokens (`sig=`, `token=`, `X-Amz-*`) are redacted from the output. Messages go
to the standard `get_eo` logger, so you can also attach your own handlers.

## Credentials summary

| Service | Where |
|---------|-------|
| NASA Earthdata (ECOSTRESS; MODIS/VIIRS and MODIS products with `source="earthdata"`) | `~/.netrc` |
| CDSE S3 | env vars, or `cdse` section of `~/.get_eo/config.json` (`~/.eof/config.json` also read) |
| Earth Engine (S2, ERA5-Land, DEM, MODIS, VIIRS, MODIS products) | `earthengine authenticate`; `gee_project=` or `EOF_GEE_PROJECT` / `GOOGLE_CLOUD_PROJECT` |
| CDS | `~/.cdsapirc` |

## Development

```bash
pip install -e ".[dev]"
pytest                 # offline tests
pytest -m network      # live tests (internet, Earthdata login)
```

Licence: AGPL-3.0-or-later (derived from [eof](https://github.com/profLewis/eof)).
