"""QA decoding for the coarse daily sensors (MODIS, VIIRS, OLCI SYN).

Each sensor has a table of named *pixel* tests: ``name -> f(qa) -> bool``,
True where the pixel must be discarded. ``qa`` is a dict of the raw QA
layers on one grid. :func:`pixel_mask` ORs the tests chosen by the user
(``mask=`` in :func:`get_eo.open_coarse`); the defaults are in
``DEFAULT_MASK``. Per-band quality (bad detectors, failed correction) is
applied separately by :func:`band_mask`.

Bit layouts follow the product user guides:

* MODIS C6.1 MOD09GA ``state_1km`` and ``QC_500m`` (MOD09 User Guide v1.4).
* VIIRS C2 VNP09GA ``SurfReflect_QF1..QF7`` (VNP09 User Guide v2).
* Sentinel-3 SY_2_SYN ``flags.nc``; masks are looked up by *name* from the
  file's own ``flag_meanings``, so the bit values are not hard-coded.

eof (``_cloud_masks.py``) had the MODIS ``state_1km`` bits right but
decoded VIIRS cloud confidence from the wrong bits and read OLCI L1
quality flags; those are fixed here.
"""

from __future__ import annotations

import numpy as np


def bits(a, start: int, n: int = 1):
    """Unsigned value of ``n`` bits of ``a`` starting at bit ``start``."""
    return (np.asarray(a).astype(np.uint32) >> start) & ((1 << n) - 1)


# ---------------------------------------------------------------------------
# MODIS (MOD09GA / MYD09GA)
# ---------------------------------------------------------------------------
# state_1km: 0-1 cloud state (0 clear, 1 cloudy, 2 mixed, 3 not set/assumed
# clear), 2 shadow, 3-5 land/water (1 = land), 6-7 aerosol (3 = high),
# 8-9 cirrus (0 none .. 3 high), 10 internal cloud, 11 fire,
# 12 MOD35 snow/ice, 13 adjacent to cloud, 14 BRDF corrected,
# 15 internal snow.
# QC_500m: 0-1 MODLAND (2 = not produced, cloud; 3 = not produced, other),
# 2-5 + 4*(b-1) band b quality, 30 atmos. corrected, 31 adjacency corrected.

MODIS_TESTS = {
    "cloud": lambda q: np.isin(bits(q["state_1km"], 0, 2), (1, 2))
                       | (bits(q["state_1km"], 10) == 1),
    "shadow": lambda q: bits(q["state_1km"], 2) == 1,
    "cirrus": lambda q: bits(q["state_1km"], 8, 2) >= 2,
    "adjacent": lambda q: bits(q["state_1km"], 13) == 1,
    "snow": lambda q: (bits(q["state_1km"], 12) == 1)
                      | (bits(q["state_1km"], 15) == 1),
    "aerosol": lambda q: bits(q["state_1km"], 6, 2) == 3,
    "water": lambda q: bits(q["state_1km"], 3, 3) != 1,
    "fire": lambda q: bits(q["state_1km"], 11) == 1,
    "not_produced": lambda q: bits(q["qc_500m"], 0, 2) >= 2,
}
MODIS_DEFAULT = ("cloud", "shadow", "cirrus", "adjacent", "snow", "aerosol",
                 "not_produced")

# QC_500m band codes treated as bad: 7 noisy detector, 8 dead detector,
# 9 SZA >= 86, 11 missing input, 13 correction out of bounds, 14 L1B
# faulty, 15 not processed. (10, SZA 85-86, and 12, internal constant
# used for an atmospheric input, are kept.)
MODIS_BAD_BAND_CODES = (7, 8, 9, 11, 13, 14, 15)


def modis_band_mask(qc_500m, band_index: int):
    """True where band ``band_index`` (1..7) is flagged bad in QC_500m."""
    code = bits(qc_500m, 2 + 4 * (band_index - 1), 4)
    return np.isin(code, MODIS_BAD_BAND_CODES)


# ---------------------------------------------------------------------------
# VIIRS (VNP09GA / VJ109GA)
# ---------------------------------------------------------------------------
# QF1: 0-1 cloud mask quality, 2-3 cloud confidence (0 confident clear,
#      1 probably clear, 2 probably cloudy, 3 confident cloudy), 4 night,
#      5 low sun, 6-7 sun glint.
# QF2: 0-2 land/water (0 land & desert, 1 land no desert, 2 inland water,
#      3 sea, 5 coastal), 3 cloud shadow, 4 heavy aerosol, 5 snow/ice,
#      6 thin cirrus (reflective), 7 thin cirrus (emissive).
# QF3: bad SDR M1 M2 M3 M4 M5 M7 M8 M10 (bits 0-7).
# QF4: bad SDR M11 I1 I2 I3 (bits 0-3), 4 bad AOT, 5 missing AOT, ...
# QF5: 2-7 bad SR M1 M2 M3 M4 M5 M7.
# QF6: 0-5 bad SR M8 M10 M11 I1 I2 I3.
# QF7: 0 snow present, 1 adjacent to cloud, 2-3 aerosol (3 high),
#      4 thin cirrus.

VIIRS_TESTS = {
    "cloud": lambda q: bits(q["qf1"], 2, 2) >= 2,
    "shadow": lambda q: bits(q["qf2"], 3) == 1,
    "cirrus": lambda q: (bits(q["qf2"], 6) == 1) | (bits(q["qf2"], 7) == 1)
                        | (bits(q["qf7"], 4) == 1),
    "adjacent": lambda q: bits(q["qf7"], 1) == 1,
    "snow": lambda q: (bits(q["qf2"], 5) == 1) | (bits(q["qf7"], 0) == 1),
    "aerosol": lambda q: (bits(q["qf2"], 4) == 1)
                         | (bits(q["qf7"], 2, 2) == 3),
    "night": lambda q: (bits(q["qf1"], 4) == 1) | (bits(q["qf1"], 5) == 1),
    "glint": lambda q: bits(q["qf1"], 6, 2) != 0,
    "water": lambda q: bits(q["qf2"], 0, 3) > 1,
}
VIIRS_DEFAULT = ("cloud", "shadow", "cirrus", "adjacent", "snow", "aerosol",
                 "night")

# band -> [(QF layer, bit), ...] whose set bit marks the band bad
VIIRS_BAND_BITS = {
    "M1": [("qf3", 0), ("qf5", 2)], "M2": [("qf3", 1), ("qf5", 3)],
    "M3": [("qf3", 2), ("qf5", 4)], "M4": [("qf3", 3), ("qf5", 5)],
    "M5": [("qf3", 4), ("qf5", 6)], "M7": [("qf3", 5), ("qf5", 7)],
    "M8": [("qf3", 6), ("qf6", 0)], "M10": [("qf3", 7), ("qf6", 1)],
    "M11": [("qf4", 0), ("qf6", 2)], "I1": [("qf4", 1), ("qf6", 3)],
    "I2": [("qf4", 2), ("qf6", 4)], "I3": [("qf4", 3), ("qf6", 5)],
}


def viirs_band_mask(qa: dict, band: str):
    """True where ``band`` is flagged bad (bad SDR or bad SR) in QF3-QF6."""
    out = None
    for layer, b in VIIRS_BAND_BITS[band]:
        m = bits(qa[layer], b) == 1
        out = m if out is None else out | m
    return out


# ---------------------------------------------------------------------------
# Sentinel-3 SYN (OLCI SDR)
# ---------------------------------------------------------------------------
# Flags are tested by name; ``flag_bits`` gives name -> (layer, mask) read
# from flags.nc. No cloud-shadow flag exists in SY_2_SYN.

OLCI_TESTS_BY_NAME = {
    "cloud": [("cloud_flags", "CLOUD"), ("cloud_flags", "CLOUD_AMBIGUOUS"),
              ("syn_flags", "SYN_cloud"), ("syn_flags", "SYN_partly_cloudy")],
    "adjacent": [("cloud_flags", "CLOUD_MARGIN")],
    "snow": [("cloud_flags", "SNOW_ICE"), ("syn_flags", "SYN_snow_risk")],
    "invalid": [("olc_flags", "OLC_invalid"),
                ("olc_flags", "OLC_summary_saturated"),
                ("olc_flags", "OLC_dubious"), ("syn_flags", "SYN_no_olc")],
    "retrieval": [("syn_flags", "SYN_high_error"),
                  ("syn_flags", "SYN_SDR_OOR")],
    "glint": [("olc_flags", "OLC_sun_glint_risk")],
    "water": [("syn_flags", "!SYN_land")],     # '!' = flag NOT set
}
OLCI_DEFAULT = ("cloud", "adjacent", "snow", "invalid", "retrieval")

# Stored layer name in flags.nc -> name used in the Dataset
OLCI_FLAG_LAYERS = {"CLOUD_flags": "cloud_flags", "OLC_flags": "olc_flags",
                    "SYN_flags": "syn_flags"}


def flag_table(attrs_by_layer: dict) -> dict:
    """``{layer: {meaning: mask}}`` from CF ``flag_masks``/``flag_meanings``."""
    out = {}
    for layer, attrs in attrs_by_layer.items():
        names = attrs["flag_meanings"]
        if isinstance(names, bytes):
            names = names.decode()
        out[layer] = dict(zip(str(names).split(),
                              np.atleast_1d(attrs["flag_masks"]).tolist()))
    return out


def olci_tests(table: dict) -> dict:
    """Pixel tests for SYN flags, given :func:`flag_table` output."""
    def make(spec):
        def f(q):
            m = None
            for layer, name in spec:
                neg = name.startswith("!")
                name = name.lstrip("!")
                if name not in table.get(layer, {}):
                    continue
                v = (np.asarray(q[layer]).astype(np.uint32)
                     & np.uint32(table[layer][name])) != 0
                v = ~v if neg else v
                m = v if m is None else m | v
            return m if m is not None else np.zeros(
                np.shape(next(iter(q.values()))), bool)
        return f
    return {k: make(v) for k, v in OLCI_TESTS_BY_NAME.items()}


# ---------------------------------------------------------------------------

def pixel_mask(tests: dict, names, qa: dict) -> np.ndarray:
    """OR of the named tests: True where the pixel is discarded."""
    unknown = set(names) - set(tests)
    if unknown:
        raise ValueError(f"Unknown mask flags {sorted(unknown)}; "
                         f"available: {sorted(tests)}")
    shape = np.shape(next(iter(qa.values())))
    out = np.zeros(shape, bool)
    for n in names:
        out |= np.asarray(tests[n](qa), bool)
    return out
