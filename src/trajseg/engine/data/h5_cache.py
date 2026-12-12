"""Fork-safe process-local LRU cache for read-only HDF5 file handles."""

from __future__ import annotations

import os
from collections import OrderedDict

import h5py


class H5HandleCache:
    """Process-local LRU cache of read-only HDF5 handles (safe across DataLoader worker forks)."""

    def __init__(self, max_open: int = 8) -> None:
        self._max_open = max(1, int(max_open))
        self._pid = os.getpid()
        self._handles: OrderedDict[str, h5py.File] = OrderedDict()

    def _reset_if_forked(self) -> None:
        pid = os.getpid()
        if pid != self._pid:
            self._handles = OrderedDict()
            self._pid = pid

    def get(self, file_path: str) -> h5py.File:
        self._reset_if_forked()
        hf = self._handles.get(file_path)
        if hf is not None:
            self._handles.move_to_end(file_path)
            return hf
        hf = h5py.File(file_path, "r")
        self._handles[file_path] = hf
        while len(self._handles) > self._max_open:
            _, oldest = self._handles.popitem(last=False)
            try:
                oldest.close()
            except Exception:
                pass
        return hf

    def close(self) -> None:
        for hf in self._handles.values():
            try:
                hf.close()
            except Exception:
                pass
        self._handles.clear()

    def __getstate__(self) -> dict[str, int]:
        return {"_max_open": self._max_open}

    def __setstate__(self, state: dict[str, int]) -> None:
        self._max_open = state["_max_open"]
        self._pid = os.getpid()
        self._handles = OrderedDict()
