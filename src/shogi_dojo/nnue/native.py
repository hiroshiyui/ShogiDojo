"""Compiles and calls the fast C++ decoder (``_decoder.cpp``).

Python would decode a few thousand positions per second; training needs
hundreds of thousands. The C++ file is compiled the first time it is needed
(takes a few seconds) and kept in ``$SHOGIDOJO_DATA_DIR/cache``, or in
``~/.cache/shogi_dojo`` if that variable is not set. This needs a C++
compiler: ``g++`` or ``clang++``, or another one named in ``$CXX``.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .features import NUM_PIECES
from .packed_sfen import RECORD_SIZE
from .paths import DATA_DIR_VARIABLE

_SOURCE = Path(__file__).with_name("_decoder.cpp")
_FLAGS = ["-O3", "-std=c++17", "-shared", "-fPIC", "-pthread"]


@functools.cache
def _library() -> ctypes.CDLL:
    # The name contains a hash of the source, so an edited file is recompiled.
    digest = hashlib.sha256(_SOURCE.read_bytes() + " ".join(_FLAGS).encode()).hexdigest()[:16]
    data_dir = os.environ.get(DATA_DIR_VARIABLE)
    if data_dir:
        cache = Path(data_dir).expanduser() / "cache"
    else:
        cache = Path.home() / ".cache" / "shogi_dojo"
    target = cache / f"decoder-{digest}.so"
    if not target.exists():
        compiler = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            raise RuntimeError("NNUE training needs a C++ compiler (g++ or clang++)")
        cache.mkdir(parents=True, exist_ok=True)
        # Compile to a temporary name first, so that two programs starting at
        # the same time never load a half-written file.
        with tempfile.TemporaryDirectory(dir=cache) as folder:
            output = Path(folder) / "decoder.so"
            subprocess.run([compiler, *_FLAGS, str(_SOURCE), "-o", str(output)], check=True)
            os.replace(output, target)
    library = ctypes.CDLL(str(target))
    library.decode_records.restype = ctypes.c_int64
    library.decode_records.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    return library


def decode_records(
    data: np.ndarray, threads: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decode raw 40-byte records (a uint8 array).

    Returns, for N records:

    - pieces ``(N, 2, 38)`` int16: BonaPiece numbers; ``[:, 0]`` from the side
      to move's view, ``[:, 1]`` from the opponent's
    - kings ``(N, 2)`` uint8: each player's own king, seen by that player
    - scores ``(N,)`` int16 and results ``(N,)`` int8, side to move's view
    """
    data = np.ascontiguousarray(data, dtype=np.uint8).reshape(-1)
    if data.size % RECORD_SIZE:
        raise ValueError(f"data length {data.size} is not a multiple of {RECORD_SIZE}")
    count = data.size // RECORD_SIZE
    pieces = np.empty((count, 2, NUM_PIECES), dtype=np.int16)
    kings = np.empty((count, 2), dtype=np.uint8)
    scores = np.empty(count, dtype=np.int16)
    results = np.empty(count, dtype=np.int8)
    broken = _library().decode_records(
        data.ctypes.data, count, threads, pieces.ctypes.data, kings.ctypes.data,
        scores.ctypes.data, results.ctypes.data)
    if broken >= 0:
        raise ValueError(f"record {broken} is not a valid packed position")
    return pieces, kings, scores, results
