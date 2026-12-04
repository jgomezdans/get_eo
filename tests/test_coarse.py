"""Offline tests for the daily coarse sensors (MODIS, VIIRS, OLCI SYN)."""
import io

import dask.array as da
import h5py
import numpy as np
import pytest
from pyproj import CRS, Transformer

from get_eo import _modis
from get_eo._aoi import resolve_aoi
from get_eo._coarse import (
    SINU, Granule, OutGrid, SwathMap, assemble, nominal_time,
    relative_azimuth, sinu_tile_of, target_grid, warp,
)
from get_eo._coarse_qa import (
    MODIS_TESTS, OLCI_DEFAULT, VIIRS_TESTS, bits, flag_table,
    modis_band_mask, olci_tests, pixel_mask, viirs_band_mask,
)
from get_eo._grid import Bounds
from get_eo._httprange import RangeFile, chunk_ranges, read_window
from get_eo._olci import _interp_cols, _tp_window
from get_eo._schema import validate_obs_dataset

SITE = (-96.4701, 41.1649)        # US-Ne2: MODIS tile h10v04


# ------------------------------------------------------------------- grid
def test_sinusoidal_tile_of_site():
    x, y = Transformer.from_crs(4326, SINU, always_xy=True).transform(*SITE)
    assert sinu_tile_of(x, y) == (10, 4)
    g = _modis.tile_grid("h10v04", _modis.RES_500)
    # origin as stored in the MOD09GA h10v04 file header
    assert g.x0 == pytest.approx(-8895604.157, abs=1e-2)
    assert g.y0 == pytest.approx(5559752.598, abs=1e-2)
    assert g.nx == 2400


def test_granule_id_parsing():
    gid = "MOD09GA.A2020183.h10v04.061.2020337023622"
    assert _modis.granule_tile(gid) == "h10v04"
    assert _modis.granule_date(gid) == np.datetime64("2020-07-01")


def test_nominal_time_is_local_solar():
    t = nominal_time(np.datetime64("2020-07-01"), -90.0, 10.5)
    assert t == np.datetime64("2020-07-01T16:30:00", "ns")


def test_relative_azimuth_folds():
    np.testing.assert_allclose(
        relative_azimuth([10, 350, 100, 0], [20, 10, 280, 180]),
        [10, 20, 180, 180])


def test_target_grid_snaps_to_res():
    g = target_grid(resolve_aoi(SITE, 1500), None, 300)
    assert g.crs.to_epsg() == 32614
    b = g.bounds
    assert all(abs(v / 300 - round(v / 300)) < 1e-9
               for v in (b.xmin, b.xmax, b.ymin, b.ymax))


def test_warp_average_downsamples():
    src = OutGrid(CRS.from_epsg(32614), Bounds(0, 0, 400, 400), 100)
    dst = OutGrid(CRS.from_epsg(32614), Bounds(0, 0, 400, 400), 200)
    a = np.arange(16, dtype="float32").reshape(4, 4)
    a[0, 0] = np.nan                          # NaN is ignored
    out = warp(a, src.transform, src.crs, dst, "average")
    assert out[0, 0] == pytest.approx(np.mean([1, 4, 5]))
    assert out[1, 1] == pytest.approx(np.mean([10, 11, 14, 15]))
    q = warp(np.full((4, 4), 7, "uint16"), src.transform, src.crs, dst,
             fill=65535)
    assert q.dtype == np.uint16 and (q == 7).all()


# ------------------------------------------------------------------- swath
def _swath(grid, n=40):
    """A slightly rotated 'swath' of lon/lat covering ``grid``."""
    t = Transformer.from_crs(grid.crs, 4326, always_xy=True)
    b = grid.bounds
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    ang = np.radians(10)
    step = (b.xmax - b.xmin) / (n - 8)
    x0, y0 = b.xmin - 4 * step, b.ymax + 4 * step
    x = x0 + step * (j * np.cos(ang) + i * np.sin(ang))
    y = y0 - step * (i * np.cos(ang) - j * np.sin(ang))
    lon, lat = t.transform(x, y)
    return np.asarray(lon), np.asarray(lat), x, y


def test_swath_nearest_and_average():
    grid = OutGrid(CRS.from_epsg(32614), Bounds(700000, 4560000, 703000,
                                                 4563000), 300.0)
    lon, lat, x, y = _swath(grid)
    nn = SwathMap.build(lon, lat, grid, "nearest", 300)
    out = nn.apply(x)                        # resample the x coordinate
    gx, _ = grid.centres_xy()
    assert np.nanmax(np.abs(out - gx)) < 300
    av = SwathMap.build(lon, lat, grid, "average", 300)
    out = av.apply(x.astype("float32"))
    assert np.nanmax(np.abs(out - gx)) < 200
    m = np.zeros(x.shape, bool)
    assert np.nanmax(av.fraction(m)) == 0
    flags = np.where(x > gx.mean(), 4, 1).astype("uint8")
    assert set(np.unique(av.apply(flags))) <= {1, 4, 5}


def test_tp_window_and_interp():
    nrow, ntc = 100, 5
    lon = np.tile(np.linspace(-100, -90, ntc), (nrow, 1))
    lat = np.tile(np.linspace(45, 40, nrow)[:, None], (1, ntc))
    rs, cs = _tp_window({"lon": lon, "lat": lat}, nrow, 257,
                        (-96, 42, -94, 43))
    assert rs.start <= 40 and rs.stop >= 60
    assert cs.start == 64 and cs.stop == 3 * 64 + 1
    az = np.array([[350.0, 10.0, 30.0]])
    got = _interp_cols(az, np.array([0, 32, 64, 96]), azimuth=True)
    np.testing.assert_allclose(got[0], [350, 0, 10, 20], atol=1e-6)


# -------------------------------------------------------------------- QA
def test_bits():
    assert bits(0b1101100, 2, 3) == 0b011
    assert bits(np.uint32(1 << 31), 31) == 1


def test_modis_state_tests():
    q = {"state_1km": np.array([0b00, 0b01, 0b10, 0b11, 1 << 2, 1 << 13,
                                0b11 << 8, 0b01 << 8, 1 << 12, 0b001 << 3],
                               "uint16"),
         "qc_500m": np.zeros(10, "uint32")}
    cloud = MODIS_TESTS["cloud"](q)
    assert cloud.tolist()[:4] == [False, True, True, False]  # 3 = assumed clear
    assert MODIS_TESTS["shadow"](q)[4] and MODIS_TESTS["adjacent"](q)[5]
    assert MODIS_TESTS["cirrus"](q)[6] and not MODIS_TESTS["cirrus"](q)[7]
    assert MODIS_TESTS["snow"](q)[8]
    assert not MODIS_TESTS["water"](q)[9] and MODIS_TESTS["water"](q)[0]


def test_modis_band_quality():
    qc = np.array([0, 7 << 2, 7 << 6, 12 << 2, 15 << 26], "uint32")
    assert modis_band_mask(qc, 1).tolist() == [False, True, False, False, False]
    assert modis_band_mask(qc, 2).tolist() == [False, False, True, False, False]
    assert modis_band_mask(qc, 7)[4]


def test_viirs_tests():
    z = np.zeros(4, "uint8")
    q = {f"qf{i}": z.copy() for i in range(1, 8)}
    q["qf1"][:] = [0b0000, 0b0100, 0b1000, 0b1100]     # cloud confidence
    assert VIIRS_TESTS["cloud"](q).tolist() == [False, False, True, True]
    q["qf2"][1] = 1 << 3
    q["qf7"][2] = 1 << 1
    assert VIIRS_TESTS["shadow"](q)[1] and VIIRS_TESTS["adjacent"](q)[2]
    q["qf3"][0] = 1 << 4                                # bad M5 SDR
    q["qf6"][3] = 1 << 3                                # bad I1 SR
    assert viirs_band_mask(q, "M5").tolist() == [True, False, False, False]
    assert viirs_band_mask(q, "I1").tolist() == [False, False, False, True]


def test_olci_tests_by_flag_name():
    table = flag_table({
        "cloud_flags": {"flag_masks": np.array([1, 2, 4, 8]),
                        "flag_meanings": b"CLOUD CLOUD_AMBIGUOUS CLOUD_MARGIN SNOW_ICE"},
        "olc_flags": {"flag_masks": np.array([4096, 16]),
                      "flag_meanings": "OLC_land OLC_invalid"},
        "syn_flags": {"flag_masks": np.array([16, 1]),
                      "flag_meanings": "SYN_land SYN_cloud"},
    })
    q = {"cloud_flags": np.array([0, 1, 4, 8, 0, 0], "uint8"),
         "olc_flags": np.array([4096, 4096, 4096, 4096, 16, 4096], "uint16"),
         "syn_flags": np.array([16, 16, 16, 16, 16, 0], "uint16")}
    t = olci_tests(table)
    assert pixel_mask(t, OLCI_DEFAULT, q).tolist() == [
        False, True, True, True, True, False]
    assert t["water"](q).tolist() == [False] * 5 + [True]
    with pytest.raises(ValueError):
        pixel_mask(t, ("nonsense",), q)


# ------------------------------------------------------------- range file
class _FakeSession:
    """Serves ``data`` for HTTP Range requests."""
    def __init__(self, data):
        self.data, self.calls = data, 0

    def get(self, url, headers=None, **kw):
        a, b = headers["Range"].split("=")[1].split("-")
        a, b = int(a), min(int(b), len(self.data) - 1)
        self.calls += 1

        class R:
            status_code = 206
            content = self.data[a:b + 1]
            headers = {"Content-Range": f"bytes {a}-{b}/{len(self.data)}"}

            def raise_for_status(self):
                pass
        R.url = url
        return R()


def test_range_file_reads_hdf5_window():
    buf = io.BytesIO()
    a = np.arange(300 * 400, dtype="int16").reshape(300, 400)
    with h5py.File(buf, "w") as h:
        h.create_dataset("v", data=a, chunks=(30, 400), compression="gzip")
    s = _FakeSession(buf.getvalue())
    f = RangeFile("https://example/x.h5", s, block=4096)
    with h5py.File(f, "r") as h:
        d = h["v"]
        assert len(chunk_ranges(d, slice(35, 70), slice(0, 10))) == 2
        got = read_window(d, slice(35, 70), slice(100, 110), f)
    np.testing.assert_array_equal(got, a[35:70, 100:110])
    assert f.nbytes < len(buf.getvalue())


# ------------------------------------------------------- MODIS end to end
def test_modis_granule_masking_and_dataset(monkeypatch, tmp_path):
    geom = resolve_aoi(SITE, 1500)
    g500 = _modis.tile_grid("h10v04", _modis.RES_500)
    g1k = _modis.tile_grid("h10v04", _modis.RES_1K)
    from get_eo._grid import aoi_bounds
    nb = aoi_bounds(geom, g1k, _modis.RES_1K)
    w5, w1 = nb.pixel_window(g500), nb.pixel_window(g1k)
    ny, nx = w5[2], w5[3]

    def fake_raw(href, win500, win1k, bands, folder):
        r500 = {b: np.full((ny, nx), 1000 * (i + 1), "int16")
                for i, b in enumerate(bands)}
        r500["B01"][0, 0] = -28672                       # fill
        qc = np.zeros((ny, nx), "uint32")
        qc[0, 1] = 8 << 6                                # band 2 dead detector
        r500["qc_500m"] = qc
        st = np.zeros((ny // 2, nx // 2), "uint16")
        st[-1, -1] = 1                                   # cloudy 1 km cell
        r1k = {"state_1km": st,
               "sza": np.full(st.shape, 3000, "int16"),
               "saa": np.full(st.shape, -9000, "int16"),  # -90 -> 270
               "vza": np.full(st.shape, 1000, "int16"),
               "vaa": np.full(st.shape, 9000, "int16")}
        return r500, r1k

    monkeypatch.setattr(_modis, "_read_modis_raw", fake_raw)
    ctx = _modis.GriddedContext(
        "modis", _modis.MODIS_BANDS, ("cloud", "shadow"), w5, w1, nb, OutGrid(SINU, nb, _modis.RES_500),
        False, "nearest", 0.5, str(tmp_path))
    g = Granule("MOD09GA.A2020183.h10v04.061.x", np.datetime64(
        "2020-07-01T16:55", "ns"), "terra", "https://x/y.hdf")
    r = _modis.read_gridded(g, ctx)
    assert np.isnan(r["obs"][0, 0, 0]) and r["obs"][1, 0, 0] == pytest.approx(0.2)
    assert np.isnan(r["obs"][1, 0, 1]) and r["obs"][0, 0, 1] == pytest.approx(0.1)
    assert not r["valid"][-2:, -2:].any() and r["valid"][:-2, :-2].all()
    assert np.isnan(r["obs"][:, -1, -1]).all()
    assert r["saa"][0, 0] == pytest.approx(270) and r["vza"][0, 0] == pytest.approx(10)

    ds = assemble([g], lambda gr: _modis.read_gridded(gr, ctx),
                  grid=ctx.out, ax=nb.coords(_modis.RES_1K)[0],
                  ay=nb.coords(_modis.RES_1K)[1], bands=ctx.bands,
                  wl=[_modis.MODIS_WL[b] for b in ctx.bands],
                  qa_dtypes={"state_1km": "uint16", "qc_500m": "uint32"},
                  aoi=geom, attrs=dict(sensor="modis", product="t",
                                       source="earthdata", tile="h10v04"))
    assert isinstance(ds.obs.data, da.Array) and isinstance(ds.vza.data, da.Array)
    validate_obs_dataset(ds)                 # does not compute the angles
    c = ds.compute()
    assert c.raa.values[0, 0, 0] == pytest.approx(180)
    assert c.state_1km.dtype == np.uint16


# ------------------------------------------------------------------ live
@pytest.mark.network
def test_live_viirs_and_olci_one_day():
    import get_eo as geo
    d = geo.open_coarse(SITE, "2020-07-10", "2020-07-10", ("viirs", "olci"),
                        buffer_m=1500, platforms={"viirs": ["snpp"]}, res=500,
                        source="earthdata")
    for k, ds in d.items():
        c = ds.compute()
        assert c.rio.crs.to_epsg() == 32614
        assert np.isfinite(c.vza.values).all() and (c.raa.values <= 180).all()
        assert c.valid.values.mean() > 0.5                  # clear day
        red, nir = ("I1", "I2") if k == "viirs" else ("Oa08", "Oa17")
        ndvi = ((c.obs.sel(band=nir) - c.obs.sel(band=red))
                / (c.obs.sel(band=nir) + c.obs.sel(band=red)))
        assert 0.6 < float(ndvi.mean()) < 0.95              # July maize/soy


# -------------------------------------------------------------------- GEE
class _FakeImg:
    def __init__(self, *a, **k):
        pass

    def __getattr__(self, name):              # select/unmask/rename/toDouble
        return lambda *a, **k: self


def test_gee_raw_matches_dn_layout(monkeypatch):
    """GEE VIIRS values (already scaled) come back as HDF-style DNs."""
    import types
    from get_eo import _coarse_gee, _gee
    seen = []

    def compute_pixels(req):
        g = req["grid"]
        seen.append((g["crsCode"], g["affineTransform"]["scaleX"],
                     g["affineTransform"]["translateX"]))
        ny, nx = g["dimensions"]["height"], g["dimensions"]["width"]
        names = ["I1", "M1"] + [f"QF{i}" for i in range(1, 8)] + [
            "SolarZenith", "SolarAzimuth", "SensorZenith", "SensorAzimuth"]
        a = np.zeros((ny, nx), dtype=[(n, "f8") for n in names])
        a["I1"], a["M1"], a["QF1"] = 0.1234, -2.8672, 12
        a["SolarAzimuth"] = -90.0
        return a

    ee = types.SimpleNamespace(
        Image=_FakeImg, data=types.SimpleNamespace(computePixels=compute_pixels))
    ee.Image.constant = staticmethod(lambda *a: _FakeImg())
    monkeypatch.setattr(_gee, "init_ee", lambda project=None, need_xee=True: ee)
    b = Bounds(-8085000.0, 4572000.0, -8085000.0 + 4 * _modis.RES_1K,
               4572000.0 + 2 * _modis.RES_1K)
    r500, r1k = _coarse_gee.read_gee_raw("NASA/VIIRS/002/VNP09GA/2020_07_01",
                                         "viirs", b, ("I1", "M1"),
                                         _modis.RES_500, _modis.RES_1K)
    assert r500["I1"].shape == (4, 8) and r1k["M1"].shape == (2, 4)
    assert r500["I1"][0, 0] == 1234 and r1k["M1"][0, 0] == -28672   # fill
    assert r1k["qf1"].dtype == np.uint8 and r1k["qf1"][0, 0] == 12
    assert r1k["saa"][0, 0] == -9000
    assert seen[0] == ("SR-ORG:6974", _modis.RES_500, b.xmin)


@pytest.mark.network
def test_live_modis_gee_default():
    import get_eo as geo
    ds = geo.open_coarse(SITE, "2020-07-10", "2020-07-10", ["modis"],
                         buffer_m=1500)["modis"]
    assert ds.attrs["source"] == "gee"
    c = ds.compute()
    assert list(c.platform.values) == ["terra", "aqua"]
    assert np.isfinite(c.vza.values).all() and c.valid.values.mean() > 0.5
