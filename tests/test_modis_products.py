"""Tests for open_modis_product (MODIS land products)."""

from types import SimpleNamespace

import numpy as np
import pytest

import get_eo as geo
from get_eo import _coarse_gee
from get_eo._grid import Bounds
from get_eo import _modis_products as mp
from get_eo._modis_products import (
    PRODUCTS, _mcd43_bad, _mcd64_bad, _mcd64_gee_fix, _mod11_bad, _mod13_bad,
    _modlai_bad, _select, decode, get_product,
)


@pytest.mark.parametrize("name", list(PRODUCTS))
def test_product_table_is_consistent(name):
    p = PRODUCTS[name]
    outs = p.outputs()
    assert set(p.default) <= set(outs)
    for k, la in p.layers.items():
        assert la.qa is None or la.qa in p.layers, (k, la.qa)
        assert np.dtype(la.dtype).kind in "iu"
    assert set(p.qa_bad) <= set(p.layers)
    assert set(p.gee_needs) <= set(p.layers)
    assert p.cmr.endswith("_061") and p.gee.startswith("MODIS/061/")
    # groups share one band list
    for g, keys in outs.items():
        if len(keys) > 1:
            assert all(p.layers[k].group == g for k in keys)


def test_get_product_aliases_and_errors():
    assert get_product("albedo").name == "MCD43A3"
    assert get_product("lai").name == "MCD15A3H"
    assert get_product("burned_area").name == "MCD64A1"
    assert get_product("mod15a2h").name == "MOD15A2H"
    assert get_product("MCD64A1.061").name == "MCD64A1"
    with pytest.raises(ValueError, match="Unknown MODIS product"):
        get_product("MOD09GQ")


def test_decode_scale_offset_and_valid_range():
    la = PRODUCTS["MCD15A3H"].layers["lai"]
    v = decode(np.array([0, 25, 100, 101, 254, 255], "uint8"), la)
    np.testing.assert_allclose(v[:3], [0.0, 2.5, 10.0])
    assert np.isnan(v[3:]).all()
    em = PRODUCTS["MOD11A1"].layers["emis_31"]
    v = decode(np.array([0, 1, 255], "uint8"), em)
    assert np.isnan(v[0])
    np.testing.assert_allclose(v[1:], [0.492, 1.0], atol=1e-6)


def test_qa_decoders():
    # LAI: SCF_QC in bits 5-7, cloud in bits 3-4
    qc = np.array([0, 1 << 5, 2 << 5, 4 << 5, 1 << 3], "uint8")
    assert _modlai_bad(qc, "good").tolist() == [False, False, True, True,
                                                 False]
    assert _modlai_bad(qc, "best").tolist() == [False, True, True, True,
                                                 True]
    q = np.array([0, 1, 255], "uint8")
    assert _mcd43_bad(q, "good").tolist() == [False, False, True]
    assert _mcd43_bad(q, "best").tolist() == [False, True, True]
    # MCD64: 3 = land + valid; 1 = land, invalid; 2 = water; 7 = shortened
    qa = np.array([3, 1, 2, 7], "uint8")
    assert _mcd64_bad(qa, "good").tolist() == [False, True, True, False]
    assert _mcd64_bad(qa, "best").tolist() == [False, True, True, True]
    rel = np.array([-1, 0, 1, 2, 3], "int8")
    assert _mod13_bad(rel, "good").tolist() == [True, False, False, True,
                                                 True]
    # MOD11: mandatory bits 0-1, LST error bits 6-7
    qc = np.array([0, 1, 2, 1 | (2 << 6), 1 << 6], "uint8")
    assert _mod11_bad(qc, "good").tolist() == [False, False, True, True,
                                                False]
    assert _mod11_bad(qc, "best").tolist() == [False, True, True, True, True]


def test_mcd64_gee_fix_restores_masked_codes():
    m = mp.GEE_MASKED
    raw = {"qa": np.array([3, 1, 2, 3], "int32"),
           "burn_date": np.array([m, m, m, 200], "int32"),
           "uncertainty": np.array([m, m, m, 2], "int32")}
    out = _mcd64_gee_fix(raw)
    assert out["burn_date"].tolist() == [0, -1, -2, 200]
    assert out["uncertainty"].tolist() == [0, 0, 0, 2]


def test_select_layers_and_bands():
    p = PRODUCTS["MCD43A3"]
    keys = _select(p, ["bsa"], ["b1", "nir"])
    assert keys == ("bsa_b1", "bsa_nir")
    assert len(_select(p, None, None)) == 30
    with pytest.raises(ValueError, match="Unknown MCD43A3 layers"):
        _select(p, ["albedo"], None)
    with pytest.raises(ValueError, match="Unknown MCD43A3 bands"):
        _select(p, ["bsa"], ["b9"])


def _fake_gee(monkeypatch, prod, dates):
    """search_gee/read_gee_raw stand-ins returning synthetic DNs."""
    def search(aoi, start, end, platforms, project=None, collections=None):
        return [(prod, f"{collections[prod]}/{d.replace('-', '_')}",
                 int(np.datetime64(d, "ms").astype("int64")))
                for d in dates]

    def read(image_id, p, keys, native, project=None):
        ny = int(round((native.ymax - native.ymin) / p.res))
        nx = int(round((native.xmax - native.xmin) / p.res))
        out = {}
        for k in dict.fromkeys(tuple(keys) + p.gee_needs):
            la = p.layers[k]
            if la.raw:
                a = np.zeros((ny, nx), la.dtype)
                a[0, 0] = 255 if la.dtype == "uint8" else 0
            else:
                a = np.full((ny, nx), la.valid[1] // 2, la.dtype)
            out[k] = a
        return out
    monkeypatch.setattr(_coarse_gee, "search_gee", search)
    monkeypatch.setattr(mp, "read_gee_raw", read)


def test_open_modis_product_lai(monkeypatch):
    _fake_gee(monkeypatch, "MCD15A3H", ["2020-07-03", "2020-07-07"])
    ds = geo.open_modis_product("lai", (-1.0, 52.0), "2020-07-01",
                                "2020-07-10", buffer_m=3000).compute()
    assert ds.attrs["product"] == "MCD15A3H"
    assert list(ds.time.dt.day.values) == [3, 7]
    assert ds.lai.dtype == "float32" and ds.fparlai_qc.dtype == "uint8"
    assert ds.lai.attrs["units"] == "m2 m-2"
    np.testing.assert_allclose(ds.lai.values[:, 1:, 1:], 5.0)
    # QC 255 at (0, 0): SCF_QC = 7 -> masked at 'good'
    assert np.isnan(ds.lai.values[:, 0, 0]).all()
    assert ds.rio.crs is not None and "inside_aoi" in ds


def test_open_modis_product_albedo_bands_and_reproject(monkeypatch):
    _fake_gee(monkeypatch, "MCD43A3", ["2020-07-01"])
    ds = geo.open_modis_product(
        "MCD43A3", (-1.0, 52.0), "2020-07-01", "2020-07-01", buffer_m=3000,
        layers=["bsa", "wsa"], bands=["b1", "b2", "shortwave"], res=1000,
        quality="all").compute()
    assert list(ds.band.values) == ["b1", "b2", "shortwave"]
    assert ds.bsa.dims == ("time", "band", "y", "x")
    assert "quality" not in ds
    assert ds.wl_centre.values[0] == 645.0
    assert ds.attrs["resampling"] == "average"
    assert ds.rio.crs.to_epsg() == 32630
    v = ds.bsa.values
    np.testing.assert_allclose(v[np.isfinite(v)], 16.383, rtol=1e-6)


def test_open_modis_product_spans_tiles(monkeypatch):
    dates = ["2026-06-01", "2026-07-01", "2026-08-01", "2026-09-01"]
    _fake_gee(monkeypatch, "MCD64A1", dates)
    kwargs = dict(buffer_m=600_000, layers=["burn_date"])
    args = ("MCD64A1", (-3.703790, 40.416775), dates[0], "2026-09-30")
    whole = geo.open_modis_product(*args, **kwargs)
    assert whole.sizes["time"] == 4
    assert "tile" not in whole.attrs
    for tile in ("h17v04", "h18v05"):
        clipped = geo.open_modis_product(*args, **kwargs, tile=tile)
        assert clipped.attrs["tile"] == tile
        assert whole.sizes["x"] > clipped.sizes["x"]
        assert whole.sizes["y"] > clipped.sizes["y"]
        for axis, step in (("x", mp.RES_500), ("y", -mp.RES_500)):
            full_coords = whole[axis].values
            tile_coords = clipped[axis].values
            start = round((tile_coords[0] - full_coords[0]) / step)
            assert start >= 0
            np.testing.assert_allclose(
                full_coords[start:start + len(tile_coords)], tile_coords,
                rtol=0, atol=1e-4)


def test_compute_pixels_splits_and_reassembles_native_window(monkeypatch):
    names = ["BurnDate", "QA"]
    monkeypatch.setattr(_coarse_gee, "_MAX_PIXEL_BYTES", 160)
    requests = []

    def compute_pixels(req):
        grid = req["grid"]
        width, height = (grid["dimensions"][key] for key in ("width", "height"))
        assert width * height * len(names) * 9 <= 160
        affine = grid["affineTransform"]
        col = int((affine["translateX"] - 10) / 2)
        row = int((30 - affine["translateY"]) / 2)
        requests.append((row, col))
        values = 100 * (row + np.arange(height)[:, None]) + col + np.arange(width)
        return {"BurnDate": values, "QA": values + 1}

    ee = SimpleNamespace(data=SimpleNamespace(computePixels=compute_pixels))
    image = SimpleNamespace(select=lambda bands: SimpleNamespace(toDouble=lambda: bands))
    out = _coarse_gee._pixels(ee, image, names, Bounds(10, 24, 36, 30), 2)

    assert requests == [(0, 0), (0, 8), (1, 0), (1, 8), (2, 0), (2, 8)]
    expected = 100 * np.arange(3)[:, None] + np.arange(13)
    np.testing.assert_array_equal(out["BurnDate"], expected)
    np.testing.assert_array_equal(out["QA"], expected + 1)


def test_open_modis_product_bad_args():
    with pytest.raises(ValueError, match="quality"):
        geo.open_modis_product("lai", (0, 50), "2020-01-01", "2020-01-02",
                               buffer_m=1000, quality="great")
    with pytest.raises(ValueError, match="source"):
        geo.open_modis_product("lai", (0, 50), "2020-01-01", "2020-01-02",
                               buffer_m=1000, source="planetary")


@pytest.mark.network
@pytest.mark.parametrize("prod, aoi, start, end, kw", [
    ("MCD15A3H", (-1.0, 52.0), "2020-07-01", "2020-07-10", {}),
    ("MCD64A1", (20.5, -11.5), "2020-07-01", "2020-07-31",
     {"crs": "EPSG:32734", "res": 1000}),
])
def test_live_gee_matches_earthdata(prod, aoi, start, end, kw):
    g = geo.open_modis_product(prod, aoi, start, end, buffer_m=5000,
                               source="gee", **kw).compute()
    d = geo.open_modis_product(prod, aoi, start, end, buffer_m=5000,
                               source="earthdata", **kw).compute()
    assert g.sizes["time"] > 0
    assert g.drop_vars("item_id").identical(
        d.drop_vars("item_id").assign_attrs(source="gee"))
