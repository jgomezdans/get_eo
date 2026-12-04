"""A seekable file over HTTP range requests, for reading HDF5 remotely.

``h5py`` accepts any Python file-like object, so an HDF5/netCDF-4 file can
be read with only the byte ranges it needs: metadata plus the chunks that
cover a window. That is a few MB instead of the 100 MB of a whole VIIRS
granule.

``h5py`` holds a global lock while it calls back into the file object, so
reads from one file are serial. :meth:`RangeFile.prefetch` fetches a list
of byte ranges in parallel *before* ``h5py`` asks for them; use it with
:func:`chunk_ranges` to get every chunk of a window in one round trip.
"""

from __future__ import annotations

import bisect
import io
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

from get_eo._log import short_href

log = logging.getLogger(__name__)


class RangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file.

    Parameters
    ----------
    url : str
        HTTPS URL. Redirects (e.g. Earthdata login) are followed once on
        open; later requests go straight to the final URL.
    session : requests.Session, optional
        Carries authentication (``~/.netrc`` is used by default).
    block : int
        Size of the reads made on a cache miss [bytes].
    """

    def __init__(self, url: str, session: requests.Session | None = None,
                 block: int = 256 * 1024, timeout: float = 120.0):
        super().__init__()
        self.s = session or requests.Session()
        self.block = block
        self.timeout = timeout
        self.pos = 0
        self.nreq = 0
        self.nbytes = 0
        self._starts: list[int] = []      # sorted extent starts
        self._data: list[bytes] = []
        self._lock = threading.Lock()
        r = self._retry(lambda: self.s.get(
            url, headers={"Range": "bytes=0-0"}, allow_redirects=True,
            timeout=timeout), url)
        cr = r.headers.get("Content-Range")
        if r.status_code != 206 or not cr:
            raise OSError(f"{short_href(url)} does not support range requests")
        self.url = r.url
        self.size = int(cr.split("/")[-1])
        log.debug("opened %s (%.1f MB) for range reads", short_href(url),
                  self.size / 1e6)

    # -- io API -----------------------------------------------------------
    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = off
        elif whence == io.SEEK_CUR:
            self.pos += off
        else:
            self.pos = self.size + off
        return self.pos

    def readinto(self, buf) -> int:
        n = min(len(buf), self.size - self.pos)
        if n <= 0:
            return 0
        buf[:n] = self._get(self.pos, n)
        self.pos += n
        return n

    # -- cache ------------------------------------------------------------
    @staticmethod
    def _retry(call, url, tries: int = 4):
        """``call()`` with retries on connection errors, timeouts and 5xx."""
        for k in range(tries):
            try:
                r = call()
                if r.status_code < 500 or k == tries - 1:
                    r.raise_for_status()
                    return r
            except (requests.ConnectionError, requests.Timeout) as err:
                if k == tries - 1:
                    raise
                log.warning("%s: %s; retrying (%d/%d)", short_href(url),
                            type(err).__name__, k + 1, tries - 1)
            time.sleep(1.5 * (k + 1))
        raise RuntimeError("unreachable")

    def _fetch(self, a: int, b: int) -> bytes:
        """Bytes [a, b) from the server."""
        r = self._retry(lambda: self.s.get(
            self.url, headers={"Range": f"bytes={a}-{b - 1}"},
            timeout=self.timeout), self.url)
        with self._lock:
            self.nreq += 1
            self.nbytes += len(r.content)
        return r.content

    def _add(self, a: int, data: bytes):
        with self._lock:
            i = bisect.bisect_left(self._starts, a)
            self._starts.insert(i, a)
            self._data.insert(i, data)

    def _find(self, a: int, n: int) -> bytes | None:
        """Cached bytes [a, a+n) if one extent holds them all."""
        with self._lock:
            i = bisect.bisect_right(self._starts, a) - 1
            while i >= 0:
                s, d = self._starts[i], self._data[i]
                if s <= a and a + n <= s + len(d):
                    return d[a - s:a - s + n]
                i -= 1
        return None

    def _get(self, a: int, n: int) -> bytes:
        hit = self._find(a, n)
        if hit is not None:
            return hit
        lo = (a // self.block) * self.block
        hi = min(max(-(-(a + n) // self.block) * self.block, lo), self.size)
        data = self._fetch(lo, hi)
        self._add(lo, data)
        return data[a - lo:a - lo + n]

    def prefetch(self, ranges, workers: int = 8) -> None:
        """Fetch ``[(offset, size), ...]`` in parallel into the cache."""
        todo = sorted({(int(o), int(s)) for o, s in ranges
                       if s > 0 and self._find(int(o), int(s)) is None})
        if not todo:
            return
        # merge ranges that are close together (fewer requests)
        merged = [list(todo[0])]
        for o, s in todo[1:]:
            end = merged[-1][0] + merged[-1][1]
            if o <= end + 64 * 1024:
                merged[-1][1] = max(end, o + s) - merged[-1][0]
            else:
                merged.append([o, s])
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for (o, s), data in zip(merged, pool.map(
                    lambda r: self._fetch(r[0], r[0] + r[1]), merged)):
                self._add(o, data)


def chunk_ranges(dset, rows: slice, cols: slice) -> list[tuple[int, int]]:
    """Byte ranges ``(offset, size)`` of the chunks of a 2-D h5py dataset
    that intersect ``[rows, cols]``. Empty if the dataset is contiguous."""
    if dset.chunks is None:
        return []
    cr, cc = dset.chunks
    out = []
    for r in range((rows.start // cr) * cr, rows.stop, cr):
        for c in range((cols.start // cc) * cc, cols.stop, cc):
            try:
                info = dset.id.get_chunk_info_by_coord((r, c))
            except Exception:       # chunk never written (all fill)
                continue
            out.append((info.byte_offset, info.size))
    return out


def read_window(dset, rows: slice, cols: slice, f: RangeFile | None = None,
                ) -> np.ndarray:
    """``dset[rows, cols]``, prefetching its chunks first when ``f`` is given."""
    if f is not None:
        f.prefetch(chunk_ranges(dset, rows, cols))
    return dset[rows, cols]
