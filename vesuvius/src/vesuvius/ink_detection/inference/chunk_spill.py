"""Opt-in RAM cap for native 3D chunk accumulation, with lossless disk spill.

``ChunkAccumulator3D`` keeps two float32 buffers (weighted probability sum and
weight sum) for every chunk that has received some but not all of its patch
contributions. In planned (z, y, x) order that is about one yx plane of chunks,
which grows with the volume's yx footprint (e.g. ~63 GiB for 8064 x 8064 at
128^3 chunks).

``SpillingChunkAccumulator3D`` keeps at most ``max_bytes`` of those buffers in
RAM (least recently used first out, never the chunk being updated) and writes
the others to raw float32 files. A spilled chunk is read back before its next
contribution, so every addition happens in the same order on the same float32
values as without a cap: outputs are byte-identical. Only the accumulator's
buffers are capped; model weights, activations, batches, the plan and the
operating system's file cache are not.

Safety:
- spill files are written to a temporary name and renamed, and each carries a
  CRC-32 checked on reload; a missing, short or corrupted file raises
  ``SpillError`` instead of producing output;
- the spill directory must not exist when a run starts (a leftover from an
  interrupted run is refused, or removed together with the output under
  ``--overwrite``), and it is deleted when the run ends, normally or not;
- before inference, ``preflight`` checks free space against an upper bound of
  the spill size, and every write re-checks free space.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vesuvius.ink_detection.inference import infer_full3d_tifxyz as native

LOGGER = logging.getLogger("vesuvius.ink_detection.inference.chunk_spill")
GIB = 2**30
# Free space kept on the spill drive beyond the predicted spill size.
SPILL_FREE_RESERVE_BYTES = 1 * GIB
MARKER = "ACCUMULATOR_SPILL_IN_PROGRESS"


class SpillError(RuntimeError):
    """A spill directory, file or drive problem; the run stops without writing more output."""


def spill_dir_for(args) -> Path:
    explicit = getattr(args, "accumulator_spill_dir", None)
    if explicit is not None:
        return Path(explicit)
    output = Path(args.output_zarr)
    return output.with_name(output.name + ".accum-spill")


def _chunk_nbytes(chunk, chunk_shape_zyx, array_shape_zyx) -> int:
    starts, stops = native.chunk_bounds(chunk, chunk_shape_zyx=chunk_shape_zyx, array_shape_zyx=array_shape_zyx)
    voxels = 1
    for axis in range(3):
        voxels *= stops[axis] - starts[axis]
    return 2 * 4 * voxels  # probability and weight, float32


def predict_open_chunk_peak(plan, order=None) -> tuple[int, int]:
    """Upper bound on simultaneously open chunks and their buffer bytes.

    Replays ``plan.patches`` (in ``order``, indices into it, if given) at chunk
    granularity; a chunk counts as open from its first through its last
    contributing patch.
    """

    patches = plan.patches if order is None else [plan.patches[i] for i in order]
    remaining = dict(plan.contribution_counts)
    open_bytes = open_chunks = peak_bytes = peak_chunks = 0
    opened = set()
    for patch in patches:
        start = (patch.z0, patch.y0, patch.x0)
        stop = tuple(start[axis] + plan.patch_size_zyx[axis] for axis in range(3))
        closing = []
        for chunk in native.chunks_overlapping_box(
            start, stop, chunk_shape_zyx=plan.chunk_shape_zyx, array_shape_zyx=plan.array_shape_zyx
        ):
            if chunk not in remaining:
                continue
            if chunk not in opened:
                opened.add(chunk)
                open_chunks += 1
                open_bytes += _chunk_nbytes(chunk, plan.chunk_shape_zyx, plan.array_shape_zyx)
            remaining[chunk] -= 1
            if remaining[chunk] == 0:
                closing.append(chunk)
        peak_chunks = max(peak_chunks, open_chunks)
        peak_bytes = max(peak_bytes, open_bytes)
        for chunk in closing:
            open_chunks -= 1
            open_bytes -= _chunk_nbytes(chunk, plan.chunk_shape_zyx, plan.array_shape_zyx)
    return peak_chunks, peak_bytes


@dataclass(frozen=True)
class SpillPreflight:
    spill_dir: Path
    max_bytes: int
    predicted_peak_chunks: int
    predicted_peak_bytes: int
    spill_bound_bytes: int
    free_bytes: int


def _existing_parent(path: Path) -> Path:
    path = path.resolve()
    while not path.exists():
        path = path.parent
    return path


def preflight(args, plan, *, order=None, remove_stale: bool = False) -> SpillPreflight | None:
    """Check the spill directory and free space before any output is created.

    Returns None when ``--accumulator-max-gb`` is not set (no cap, no spill).
    """

    max_gb = getattr(args, "accumulator_max_gb", None)
    if max_gb is None:
        return None
    max_bytes = int(float(max_gb) * GIB)
    spill_dir = spill_dir_for(args)
    if spill_dir.exists():
        if not remove_stale:
            raise SpillError(
                f"Accumulator spill directory {spill_dir} already exists (left by an interrupted run?). "
                "Remove it, or rerun with --overwrite to replace the output and this directory."
            )
        LOGGER.warning("Removing stale accumulator spill directory %s (--overwrite)", spill_dir)
        shutil.rmtree(spill_dir)
    peak_chunks, peak_bytes = predict_open_chunk_peak(plan, order)
    # Everything open beyond the RAM cap may be on disk at once.
    bound = max(0, peak_bytes - max_bytes)
    free = shutil.disk_usage(_existing_parent(spill_dir)).free
    LOGGER.info(
        "Accumulator cap %.2f GiB (float32 chunk buffers only; not model, activations, batches or "
        "OS file cache). Predicted peak open chunks=%d (%.2f GiB, upper bound); spill up to %.2f GiB "
        "in %s; free %.2f GiB",
        max_bytes / GIB, peak_chunks, peak_bytes / GIB, bound / GIB, spill_dir, free / GIB,
    )
    if bound and free < bound + SPILL_FREE_RESERVE_BYTES:
        raise SpillError(
            f"Not enough free space for accumulator spill in {spill_dir}: need up to "
            f"{bound / GIB:.2f} GiB plus {SPILL_FREE_RESERVE_BYTES / GIB:.0f} GiB reserve, "
            f"{free / GIB:.2f} GiB free. Raise --accumulator-max-gb or choose another "
            "--accumulator-spill-dir."
        )
    return SpillPreflight(spill_dir, max_bytes, peak_chunks, peak_bytes, bound, free)


class SpillingChunkAccumulator3D(native.ChunkAccumulator3D):
    """``ChunkAccumulator3D`` with at most ``max_bytes`` of chunk buffers in RAM."""

    def __init__(self, *, max_bytes: int, spill_dir: Path, **kwargs) -> None:
        super().__init__(**kwargs)
        if int(max_bytes) <= 0:
            raise ValueError("max_bytes must be positive")
        self.max_bytes = int(max_bytes)
        self.spill_dir = Path(spill_dir)
        self.buffers = OrderedDict()  # LRU order: least recently used first
        self._spilled: dict[native.ChunkId, tuple[int, int]] = {}  # chunk -> (nbytes, crc32)
        self._resident_bytes = 0
        self._spill_bytes = 0
        self.stats = {
            "spill_writes": 0, "spill_reads": 0, "bytes_written": 0, "bytes_read": 0,
            "peak_resident_bytes": 0, "peak_resident_chunks": 0, "peak_spill_bytes": 0,
            "peak_spill_chunks": 0, "write_seconds": 0.0, "read_seconds": 0.0,
        }
        try:
            self.spill_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            raise SpillError(f"Accumulator spill directory {self.spill_dir} already exists") from None
        (self.spill_dir / MARKER).write_text(f"pid {os.getpid()}\n", encoding="utf-8")
        self._closed = False

    # --- residency -------------------------------------------------------
    def _path(self, chunk) -> Path:
        return self.spill_dir / f"{chunk.z}_{chunk.y}_{chunk.x}.f32"

    def _nbytes(self, chunk) -> int:
        return _chunk_nbytes(chunk, self.chunk_shape_zyx, self.array_shape_zyx)

    def _make_room(self, needed: int, keep) -> None:
        while self._resident_bytes + needed > self.max_bytes:
            victim = next((c for c in self.buffers if c != keep), None)
            if victim is None:
                return  # the chunk being updated always stays resident
            self._spill(victim)

    def _spill(self, chunk) -> None:
        probability, weight = self.buffers.pop(chunk)
        nbytes = probability.nbytes + weight.nbytes
        free = shutil.disk_usage(self.spill_dir).free
        if free < nbytes + SPILL_FREE_RESERVE_BYTES:
            raise SpillError(f"Spill drive full: {free / GIB:.2f} GiB free in {self.spill_dir}")
        start = time.perf_counter()
        crc = zlib.crc32(np.ascontiguousarray(probability).view(np.uint8))
        crc = zlib.crc32(np.ascontiguousarray(weight).view(np.uint8), crc)
        path = self._path(chunk)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as handle:
            handle.write(np.ascontiguousarray(probability).view(np.uint8))
            handle.write(np.ascontiguousarray(weight).view(np.uint8))
        os.replace(tmp, path)
        self.stats["write_seconds"] += time.perf_counter() - start
        self._spilled[chunk] = (nbytes, crc)
        self._resident_bytes -= nbytes
        self._spill_bytes += nbytes
        self.stats["spill_writes"] += 1
        self.stats["bytes_written"] += nbytes
        self.stats["peak_spill_bytes"] = max(self.stats["peak_spill_bytes"], self._spill_bytes)
        self.stats["peak_spill_chunks"] = max(self.stats["peak_spill_chunks"], len(self._spilled))

    def _load(self, chunk):
        nbytes, crc = self._spilled.pop(chunk)
        path = self._path(chunk)
        start = time.perf_counter()
        try:
            raw = np.fromfile(path, dtype=np.uint8)
        except OSError as exc:
            raise SpillError(f"Cannot read accumulator spill file {path}: {exc}") from exc
        if raw.size != nbytes or zlib.crc32(raw) != crc:
            raise SpillError(f"Accumulator spill file {path} is truncated or corrupted")
        path.unlink()
        self.stats["read_seconds"] += time.perf_counter() - start
        starts, stops = self._bounds(chunk)
        shape = tuple(stops[axis] - starts[axis] for axis in range(3))
        values = raw.view(np.float32)
        half = values.size // 2
        self._spill_bytes -= nbytes
        self.stats["spill_reads"] += 1
        self.stats["bytes_read"] += nbytes
        return values[:half].reshape(shape), values[half:].reshape(shape)

    def _buffers(self, chunk):
        buffers = self.buffers.get(chunk)
        if buffers is not None:
            self.buffers.move_to_end(chunk)
            return buffers
        nbytes = self._nbytes(chunk)
        self._make_room(nbytes, keep=chunk)
        if chunk in self._spilled:
            buffers = self._load(chunk)
            self.buffers[chunk] = buffers
        else:
            buffers = super()._buffers(chunk)
        self._resident_bytes += nbytes
        self.stats["peak_resident_bytes"] = max(self.stats["peak_resident_bytes"], self._resident_bytes)
        self.stats["peak_resident_chunks"] = max(self.stats["peak_resident_chunks"], len(self.buffers))
        return buffers

    def _flush(self, chunk) -> None:
        nbytes = sum(array.nbytes for array in self.buffers[chunk])
        super()._flush(chunk)
        self._resident_bytes -= nbytes

    def flush_remaining(self) -> None:
        for chunk in sorted(self._spilled):
            self._buffers(chunk)
            self._flush(chunk)
        super().flush_remaining()
        if self._spilled or self.buffers:
            raise SpillError("Accumulator finished with unflushed chunks")

    def close(self) -> None:
        """Delete the spill directory (also after errors and interruptions)."""

        if self._closed:
            return
        self._closed = True
        self.buffers.clear()
        self._spilled.clear()
        shutil.rmtree(self.spill_dir, ignore_errors=True)
        if self.spill_dir.exists():
            LOGGER.warning("Could not remove accumulator spill directory %s", self.spill_dir)

    def summary(self) -> dict:
        return {**self.stats, "max_bytes": self.max_bytes}


def make_accumulator(args, plan, output):
    """The accumulator for a run: capped and spilling with --accumulator-max-gb, else the plain one."""

    kwargs = dict(
        output=output,
        target_chunks=set(plan.target_chunks),
        contribution_counts=plan.contribution_counts,
        chunk_shape_zyx=plan.chunk_shape_zyx,
    )
    max_gb = getattr(args, "accumulator_max_gb", None)
    if max_gb is None:
        return native.ChunkAccumulator3D(**kwargs)
    return SpillingChunkAccumulator3D(max_bytes=int(float(max_gb) * GIB), spill_dir=spill_dir_for(args), **kwargs)
