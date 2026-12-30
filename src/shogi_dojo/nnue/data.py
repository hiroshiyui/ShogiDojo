"""Streaming the training data.

The datasets are far larger than memory (nodchip's Suisho5 set is 320 GB),
but they are already shuffled. So we simply read the file from start to end:
fast even on a USB hard disk, and no index or random access is needed.
"""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .native import decode_records
from .packed_sfen import RECORD_SIZE
from .paths import resolve_data_path


@dataclass
class Batch:
    """Decoded positions; see ``native.decode_records`` for the fields."""

    pieces: torch.Tensor
    kings: torch.Tensor
    scores: torch.Tensor
    results: torch.Tensor

    def to(self, device: torch.device | str) -> "Batch":
        return Batch(*(t.to(device, non_blocking=True) for t in
                       (self.pieces, self.kings, self.scores, self.results)))

    def __len__(self) -> int:
        return len(self.scores)


class PackedSfenReader:
    """Reads part of a file of packed positions, batch by batch.

    Args:
        path: The file (see :func:`paths.resolve_data_path`).
        batch_size: Positions per batch. An incomplete last batch is dropped.
        start, count: Use only ``count`` positions from number ``start`` on
            (default: up to the end of the file). Lets one file serve as both
            training and validation data without overlap.
        threads: Decoder threads.
        pin_memory: Speeds up copying to a GPU.
    """

    def __init__(self, path: str | Path, batch_size: int, start: int = 0,
                 count: int | None = None, threads: int = 4, pin_memory: bool = False):
        self.path = resolve_data_path(path)
        available = self.path.stat().st_size // RECORD_SIZE - start
        if count is None:
            count = available
        if start < 0 or count > available:
            raise ValueError(f"{self.path} has no {count} positions from number {start} on")
        if count < batch_size:
            raise ValueError(f"{count} positions do not fill one batch of {batch_size}")
        self.batch_size, self.start, self.count = batch_size, start, count
        self.threads, self.pin_memory = threads, pin_memory

    @property
    def num_batches(self) -> int:
        return self.count // self.batch_size

    def _load(self, file) -> Batch:
        data = np.fromfile(file, dtype=np.uint8, count=self.batch_size * RECORD_SIZE)
        if data.size != self.batch_size * RECORD_SIZE:
            raise OSError(f"{self.path} ended early")
        tensors = [torch.from_numpy(a) for a in decode_records(data, self.threads)]
        if self.pin_memory:
            tensors = [t.pin_memory() for t in tensors]
        return Batch(*tensors)

    def batches(self, first: int = 0, repeat: bool = False) -> Iterator[Batch]:
        """Yield batches from number ``first`` on; ``repeat`` starts over at the end.

        A background thread prepares the next batches, so the GPU does not
        have to wait for the disk.
        """
        ready: queue.Queue = queue.Queue(maxsize=16)
        stop = threading.Event()

        def put(item) -> None:
            while not stop.is_set():
                try:
                    ready.put(item, timeout=0.2)
                    return
                except queue.Full:
                    continue

        def work() -> None:
            try:
                index = first % self.num_batches if repeat else first
                with open(self.path, "rb") as file:
                    while not stop.is_set():
                        file.seek((self.start + index * self.batch_size) * RECORD_SIZE)
                        while index < self.num_batches and not stop.is_set():
                            put(self._load(file))
                            index += 1
                        if not repeat:
                            break
                        index = 0
                put(None)
            except BaseException as error:  # shown to the user by the main thread
                put(error)

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        try:
            while (item := ready.get()) is not None:
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stop.set()
            thread.join()
