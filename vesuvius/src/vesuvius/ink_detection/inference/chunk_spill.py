"""Opt-in RAM cap for native 3D chunk accumulation, with lossless disk spill.

``ChunkAccumulator3D`` keeps two float32 buffers (weighted probability sum and
weight sum) for every chunk that has received some but not all of its patch
contributions. In planned (z, y, x) order that is about one yx plane of chunks,
which grows with the volume's yx footprint (e.g. ~63 GiB for 8064 x 8064 at
128^3 chunks).

``SpillingChunkAccumulator3D`` keeps at most ``max_bytes`` of those buffers in
RAM and writes
the others to raw float32 files: by default the chunk whose next contribution
is furthest away in the known patch execution order (Belady's rule), or the
least recently used one (``--accumulator-eviction lru``, and automatically if
the executed order ever differs from the schedule); never the chunk being
updated. A spilled chunk is read back before its next
contribution, so every addition happens in the same order on the same float32
values as without a cap: outputs are byte-identical. Only the accumulator's
buffers are capped; model weights, activations, batches, the plan and the
operating system's file cache are not.

Safety:
- spill files are written to a temporary name and renamed, and each carries a
  CRC-32 checked on reload; a missing, short or corrupted file raises
  ``SpillError`` instead of producing output;
- the spill directory must not exist when a run starts. A run creates it,
  holds an exclusive OS lock on a lock file in it for its whole lifetime and
  writes an ownership marker with a random run token. When the run ends,
  normally or not, it deletes only the files it created, then the directory
  if nothing else is in it;
- a leftover directory is refused. With ``--overwrite`` it is removed only if
  it is provably a stale spill directory: a real directory (not a link,
  junction or filesystem root) holding nothing but a well-formed marker, the
  lock file and spill files, whose lock no live run holds. Nothing is ever
  removed recursively, and a directory that is, or contains, the output, the
  input volume, the segment or the checkpoint is refused as a spill directory;
- before inference, ``preflight`` rejects caps that cannot be honoured and
  checks free space against an upper bound of the spill size, and every write
  re-checks free space.
"""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
import socket
import stat
import time
import uuid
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
# Disk allowance per spill file for allocation granularity and file-system metadata.
SPILL_FILE_OVERHEAD_BYTES = 2**20
# The smallest cap, in buffers of the largest target chunk. A chunk is the unit
# of residency, so a cap below one chunk cannot be honoured at all; at exactly
# one, the chunk receiving a contribution is the only one held, so every other
# chunk a patch touches is written out and read back for each contribution.
# Two is the smallest cap that is honoured and holds more than the chunk being
# updated. It is a floor, not a recommendation.
MIN_CAP_CHUNKS = 2
# Largest accepted cap in bytes (beyond any real machine; keeps byte counts exact).
MAX_CAP_BYTES = 2**62
MARKER = "ACCUMULATOR_SPILL_IN_PROGRESS"
LOCK = "ACCUMULATOR_SPILL.lock"
MARKER_FORMAT = "vesuvius accumulator spill directory v2"
MAX_MARKER_BYTES = 4096
_SPILL_FILE = re.compile(r"^[0-9]+_[0-9]+_[0-9]+\.(?:f32|tmp)$")
_TOKEN = re.compile(r"^[0-9a-f]{32}$")
_MARKER_KEYS = ("token", "pid", "host", "created")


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


class NextUseSchedule:
    """When each chunk is next needed, from the known patch execution order.

    Per target chunk, the increasing execution steps (positions in the patch
    order) that contribute to it, found with the same ``chunks_overlapping_box``
    the accumulator uses, plus a pointer that only moves forward. Only the
    order of evictions depends on it, never a value.
    """

    NEVER = np.iinfo(np.int64).max

    def __init__(self, starts_zyx, *, patch_size_zyx, chunk_shape_zyx, array_shape_zyx, target_chunks):
        began = time.perf_counter()
        targets = set(target_chunks)
        steps: dict = {}
        self.starts = tuple(tuple(int(v) for v in start) for start in starts_zyx)
        for step, start in enumerate(self.starts):
            stop = tuple(start[axis] + int(patch_size_zyx[axis]) for axis in range(3))
            for chunk in native.chunks_overlapping_box(
                start, stop, chunk_shape_zyx=chunk_shape_zyx, array_shape_zyx=array_shape_zyx
            ):
                if chunk in targets:
                    steps.setdefault(chunk, []).append(step)
        dtype = np.int32 if len(self.starts) < 2**31 else np.int64
        self._steps = {chunk: np.asarray(values, dtype=dtype) for chunk, values in steps.items()}
        self._pointer = dict.fromkeys(self._steps, 0)
        self.contributions = sum(len(values) for values in self._steps.values())
        self.build_seconds = time.perf_counter() - began

    @property
    def nbytes(self) -> int:
        """Approximate metadata size (arrays plus per-chunk and per-patch entries)."""

        arrays = sum(values.nbytes for values in self._steps.values())
        return arrays + 250 * len(self._steps) + 150 * len(self.starts)

    def next_use(self, chunk, step: int) -> int:
        """First execution step >= ``step`` that contributes to ``chunk``."""

        values = self._steps.get(chunk)
        if values is None:
            return self.NEVER
        position = self._pointer[chunk]
        while position < len(values) and values[position] < step:
            position += 1
        self._pointer[chunk] = position
        return int(values[position]) if position < len(values) else self.NEVER


def check_same_module(plan) -> None:
    """Fail fast if the plan's chunk ids come from another copy of ``infer_full3d_tifxyz``.

    ``ChunkId`` is a dataclass, so ids from two copies of the module never compare
    equal: the accumulator would skip every contribution and write nothing. That
    happens if the module is loaded twice, e.g. as ``__main__`` and by import.
    """

    chunk = next(iter(plan.target_chunks), None)
    if chunk is not None and type(chunk) is not native.ChunkId:
        raise SpillError(
            f"The plan's chunk ids come from module {type(chunk).__module__!r}, the accumulator's "
            f"from {native.ChunkId.__module__!r}: infer_full3d_tifxyz is loaded twice, so no "
            "prediction would be written. Run it with 'python -m "
            "vesuvius.ink_detection.inference.infer_full3d_tifxyz' or call its main()."
        )


class CheckedChunkAccumulator3D(native.ChunkAccumulator3D):
    """``ChunkAccumulator3D`` that records which chunks received all planned contributions.

    A chunk is complete when ``add_patch`` flushes it after its last planned
    contribution. ``flush_remaining`` only flushes chunks that are still missing
    contributions. Completeness depends on contribution counts, not on the
    predicted values, so all-zero predictions are complete.
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.completed_chunks: set = set()
        self.incomplete_chunks: set = set()
        self._adding = False

    def add_patch(self, **kwargs) -> None:
        self._adding = True
        try:
            super().add_patch(**kwargs)
        finally:
            self._adding = False

    def _flush(self, chunk) -> None:
        super()._flush(chunk)
        (self.completed_chunks if self._adding else self.incomplete_chunks).add(chunk)

    def check_complete(self) -> None:
        """Raise unless every target chunk received all its planned contributions."""

        missing = self.target_chunks - self.completed_chunks
        if missing:
            example = min(missing)
            raise RuntimeError(
                f"Native inference finished with {len(missing)} of {len(self.target_chunks)} target "
                f"chunks missing contributions ({len(self.incomplete_chunks)} flushed incomplete), "
                f"e.g. chunk {(example.z, example.y, example.x)}; the output is incomplete."
            )


@dataclass(frozen=True)
class SpillPreflight:
    spill_dir: Path
    max_bytes: int
    predicted_peak_chunks: int
    predicted_peak_bytes: int
    spill_bound_bytes: int
    free_bytes: int


def _is_link_or_junction(path: Path) -> bool:
    """True for a symbolic link, a Windows junction or any other reparse point."""

    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(info.st_mode):
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is not None and isjunction(path):
        return True
    reparse = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return bool(getattr(info, "st_file_attributes", 0) & reparse)


def _absolute(path) -> Path:
    return Path(os.path.abspath(os.fspath(path)))


def _forms(path) -> tuple[Path, ...]:
    """``path`` as written (absolute) and with links, junctions and short names resolved."""

    absolute = _absolute(path)
    try:
        resolved = Path(os.path.realpath(absolute))
    except (OSError, ValueError):
        return (absolute,)
    return (absolute,) if resolved == absolute else (absolute, resolved)


def _is_filesystem_root(path) -> bool:
    absolute = _absolute(path)
    return absolute.parent == absolute


def _within(child: Path, parent: Path) -> bool:
    """True if ``child`` is ``parent`` or lies inside it (case-insensitive where the OS is)."""

    child_text = os.path.normcase(str(child)).rstrip("\\/")
    parent_text = os.path.normcase(str(parent)).rstrip("\\/")
    return child_text == parent_text or child_text.startswith(parent_text + os.sep)


def _existing_parent(path) -> Path:
    """The nearest existing directory on ``path``; SpillError if even its root is missing."""

    current = _absolute(path)
    while True:
        try:
            if current.is_dir():
                return current
        except OSError:
            pass
        if current.parent == current:
            raise SpillError(
                f"No existing directory on the accumulator spill path {path}: its drive or share "
                "is not available. Choose another --accumulator-spill-dir."
            )
        current = current.parent


def cap_bytes(args) -> int | None:
    """``--accumulator-max-gb`` in bytes, or None without a cap; SpillError if unusable."""

    max_gb = getattr(args, "accumulator_max_gb", None)
    if max_gb is None:
        return None
    value = float(max_gb)
    nbytes = value * GIB
    if not math.isfinite(value) or not math.isfinite(nbytes) or nbytes > MAX_CAP_BYTES or int(nbytes) < 1:
        raise SpillError(
            f"--accumulator-max-gb must be a positive finite size of at least one byte, got {max_gb!r}"
        )
    return int(nbytes)


def _largest_chunk_nbytes(plan) -> int:
    return max(
        (_chunk_nbytes(chunk, plan.chunk_shape_zyx, plan.array_shape_zyx) for chunk in plan.target_chunks),
        default=0,
    )


def validated_cap_bytes(args, plan) -> int | None:
    """The cap in bytes, refused if it cannot be honoured for this plan's chunks."""

    max_bytes = cap_bytes(args)
    if max_bytes is None:
        return None
    largest = _largest_chunk_nbytes(plan)
    minimum = MIN_CAP_CHUNKS * largest
    if max_bytes < minimum:
        raise SpillError(
            f"--accumulator-max-gb {args.accumulator_max_gb} is below the minimum of "
            f"{minimum / GIB:.6g} GiB for this plan: {MIN_CAP_CHUNKS} chunks of {largest:,} bytes of "
            "float32 buffers each (a whole chunk is the unit held in RAM)."
        )
    return max_bytes


def _check_spill_location(spill_dir: Path, args, plan) -> None:
    """Refuse spill directories that are a root or would hold the run's inputs or output.

    Paths are compared both as written and resolved, so a link or junction on
    either path cannot hide an overlap.
    """

    spills = _forms(spill_dir)
    if any(_is_filesystem_root(spill) for spill in spills):
        raise SpillError(f"The accumulator spill directory {spill_dir} is a filesystem root")
    protected = [
        ("output", getattr(args, "output_zarr", None), True),
        ("checkpoint", getattr(args, "checkpoint", None), False),
        ("segment", getattr(args, "tifxyz_dir", None), False),
    ]
    volume = getattr(plan, "volume_path", None)
    if volume is not None and not native.is_url_like(volume):
        protected.append(("input volume", volume, True))
    for name, path, is_store in protected:
        if path is None:
            continue
        for target in _forms(path):
            for spill in spills:
                if _within(target, spill):
                    raise SpillError(
                        f"The accumulator spill directory {spill_dir} is or contains the {name} {path}; "
                        "choose a separate --accumulator-spill-dir."
                    )
                if is_store and _within(spill, target):
                    raise SpillError(
                        f"The accumulator spill directory {spill_dir} lies inside the {name} {path}; "
                        "choose a separate --accumulator-spill-dir."
                    )


def _marker_text(token: str) -> str:
    return (
        f"{MARKER_FORMAT}\ntoken {token}\npid {os.getpid()}\nhost {socket.gethostname()}\n"
        f"created {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n"
    )


def _marker_token(path: Path) -> str | None:
    """The run token of a well-formed marker file, else None (unrecognised or ambiguous)."""

    try:
        info = os.lstat(path)
        if not stat.S_ISREG(info.st_mode) or info.st_size > MAX_MARKER_BYTES:
            return None
        lines = path.read_bytes().decode("utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    if not lines or lines[0] != MARKER_FORMAT:
        return None
    fields: dict[str, str] = {}
    for line in lines[1:]:
        key, _, value = line.partition(" ")
        if key not in _MARKER_KEYS or key in fields or not value:
            return None
        fields[key] = value
    if set(fields) != set(_MARKER_KEYS) or not _TOKEN.match(fields["token"]):
        return None
    return fields["token"]


class _RunLock:
    """Exclusive OS lock on a spill directory's lock file, held for a whole run.

    The operating system releases it when the process ends, however it ends,
    so a held lock means a live run owns the directory. No process ids are
    compared, so a reused process id cannot make a live directory look stale.
    """

    def __init__(self, path: Path, *, create: bool) -> None:
        flags = os.O_RDWR | getattr(os, "O_BINARY", 0) | (os.O_CREAT | os.O_EXCL if create else 0)
        self._fd = os.open(path, flags, 0o600)
        try:
            os.lseek(self._fd, 0, os.SEEK_SET)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self._fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(self._fd)
            self._fd = None
            raise

    def is_file(self, path: Path) -> bool | None:
        """Whether ``path`` is the very file this lock holds open; None if that cannot be told."""

        if self._fd is None:
            return None
        try:
            held, present = os.fstat(self._fd), os.lstat(path)
        except OSError:
            return False
        if not held.st_ino or not present.st_ino:
            return None  # the file system reports no file identity
        return (held.st_dev, held.st_ino) == (present.st_dev, present.st_ino)

    def release(self) -> None:
        if self._fd is None:
            return
        try:
            os.lseek(self._fd, 0, os.SEEK_SET)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self._fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._fd, fcntl.LOCK_UN)
        except OSError:
            pass  # closing the descriptor releases the lock anyway
        finally:
            os.close(self._fd)
            self._fd = None


def _stale_spill_files(spill_dir: Path) -> tuple[Path, ...]:
    """Spill files of a provably stale-or-ours spill directory; SpillError otherwise."""

    def refuse(reason: str):
        raise SpillError(
            f"{spill_dir} does not look like an accumulator spill directory ({reason}), so it was "
            "left untouched. Remove it yourself if you are sure it holds nothing you need, or "
            "choose another --accumulator-spill-dir."
        )

    try:
        if _is_link_or_junction(spill_dir):
            refuse("it is a symbolic link, junction or other reparse point")
        if not spill_dir.is_dir():
            refuse("it is not a directory")
        if _is_filesystem_root(spill_dir):
            refuse("it is a filesystem root")
        files, names = [], set()
        with os.scandir(spill_dir) as entries:
            for entry in entries:
                if entry.is_symlink() or _is_link_or_junction(Path(entry.path)) or not entry.is_file(
                    follow_symlinks=False
                ):
                    refuse(f"unexpected entry {entry.name!r}")
                if entry.name in (MARKER, LOCK):
                    names.add(entry.name)
                elif _SPILL_FILE.match(entry.name):
                    files.append(Path(entry.path))
                else:
                    refuse(f"unexpected entry {entry.name!r}")
        if MARKER not in names:
            refuse("no ownership marker")
        if LOCK not in names:
            refuse("no lock file")
        if _marker_token(spill_dir / MARKER) is None:
            refuse("unrecognised or malformed ownership marker")
    except OSError as exc:
        raise SpillError(f"Cannot establish that {spill_dir} is a stale accumulator spill directory: {exc}") from exc
    return tuple(files)


def remove_stale_spill_dir(spill_dir: Path) -> None:
    """Remove a provably stale spill directory file by file; SpillError and no change otherwise."""

    spill_dir = Path(spill_dir)
    _stale_spill_files(spill_dir)
    try:
        lock = _RunLock(spill_dir / LOCK, create=False)
    except OSError as exc:
        raise SpillError(
            f"Accumulator spill directory {spill_dir} is in use by a running accumulator (or its lock "
            "cannot be taken), so it was left untouched."
        ) from exc
    try:
        files = _stale_spill_files(spill_dir)  # again, under the lock
        LOGGER.warning("Removing stale accumulator spill directory %s (--overwrite)", spill_dir)
        for path in files:
            path.unlink()
        (spill_dir / MARKER).unlink()
    except OSError as exc:
        raise SpillError(f"Could not remove stale accumulator spill directory {spill_dir}: {exc}") from exc
    finally:
        lock.release()
    try:
        (spill_dir / LOCK).unlink()
        spill_dir.rmdir()
    except OSError as exc:
        raise SpillError(
            f"Could not finish removing stale accumulator spill directory {spill_dir} ({exc}); "
            "something else may have written to it."
        ) from exc


def preflight(args, plan, *, order=None, remove_stale: bool = False) -> SpillPreflight | None:
    """Check the cap, the spill directory and free space before any output is created.

    Returns None when ``--accumulator-max-gb`` is not set (no cap, no spill).
    """

    check_same_module(plan)
    max_bytes = validated_cap_bytes(args, plan)
    if max_bytes is None:
        return None
    spill_dir = spill_dir_for(args)
    _check_spill_location(spill_dir, args, plan)
    if os.path.lexists(spill_dir):
        if not remove_stale:
            raise SpillError(
                f"Accumulator spill directory {spill_dir} already exists (left by an interrupted run?). "
                "Remove it, or rerun with --overwrite to replace the output and remove this directory "
                "if it is a stale accumulator spill directory."
            )
        remove_stale_spill_dir(spill_dir)
    peak_chunks, peak_bytes = predict_open_chunk_peak(plan, order)
    # Everything open beyond the RAM cap may be on disk at once. Whole-chunk
    # residency can leave up to one chunk of the cap unused at the peak, and a
    # spilled chunk's file still exists while room is made to read it back, so
    # allow two more chunks, plus per-file allocation and metadata overhead.
    # Temporary names are renamed onto their final name, so they add nothing.
    bound = max(0, peak_bytes - max_bytes)
    if bound:
        bound += 2 * _largest_chunk_nbytes(plan) + (peak_chunks + 2) * SPILL_FILE_OVERHEAD_BYTES
    try:
        free = shutil.disk_usage(_existing_parent(spill_dir)).free
    except OSError as exc:
        raise SpillError(f"Cannot check free space for accumulator spill in {spill_dir}: {exc}") from exc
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


class SpillingChunkAccumulator3D(CheckedChunkAccumulator3D):
    """``ChunkAccumulator3D`` with at most ``max_bytes`` of chunk buffers in RAM."""

    def __init__(
        self, *, max_bytes: int, spill_dir: Path, eviction: str = "lru", schedule=None, **kwargs
    ) -> None:
        super().__init__(**kwargs)
        if int(max_bytes) <= 0:
            raise ValueError("max_bytes must be positive")
        if eviction not in ("lru", "next-use"):
            raise ValueError(f"unknown eviction policy {eviction!r}")
        if eviction == "next-use" and schedule is None:
            raise ValueError("next-use eviction needs the patch execution schedule")
        self.eviction = eviction
        self._schedule = schedule if eviction == "next-use" else None
        self._step = -1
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
            "eviction": eviction, "schedule_fallback": False,
            "schedule_bytes": 0 if self._schedule is None else self._schedule.nbytes,
            "schedule_seconds": 0.0 if self._schedule is None else self._schedule.build_seconds,
        }
        self._token = uuid.uuid4().hex
        self._owned: set[str] = set()  # names of spill files this run created and has not removed
        self._lock: _RunLock | None = None
        self._closed = True  # nothing to clean up until the directory is ours
        try:
            self.spill_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            raise SpillError(f"Accumulator spill directory {self.spill_dir} already exists") from None
        self._closed = False
        try:
            self._lock = _RunLock(self.spill_dir / LOCK, create=True)
            with open(self.spill_dir / MARKER, "x", encoding="utf-8") as handle:
                handle.write(_marker_text(self._token))
        except BaseException:
            self.close()
            raise

    # --- residency -------------------------------------------------------
    def _path(self, chunk) -> Path:
        return self.spill_dir / f"{chunk.z}_{chunk.y}_{chunk.x}.f32"

    def _nbytes(self, chunk) -> int:
        return _chunk_nbytes(chunk, self.chunk_shape_zyx, self.array_shape_zyx)

    def add_patch(self, *, patch_start_zyx, probabilities, weights) -> None:
        if self._schedule is not None:
            self._step += 1
            starts = self._schedule.starts
            if self._step >= len(starts) or tuple(int(v) for v in starts[self._step]) != tuple(
                int(v) for v in patch_start_zyx
            ):
                # Eviction choice never changes values, so a schedule mismatch only costs speed.
                LOGGER.warning(
                    "Patch %s is not step %d of the eviction schedule; using least-recently-used "
                    "eviction for the rest of the run",
                    tuple(patch_start_zyx), self._step,
                )
                self._schedule = None
                self.stats["schedule_fallback"] = True
        super().add_patch(patch_start_zyx=patch_start_zyx, probabilities=probabilities, weights=weights)

    def _victim(self, keep):
        if self._schedule is None:
            return next((c for c in self.buffers if c != keep), None)
        victim, furthest = None, -1
        for chunk in self.buffers:  # least recently used first, so ties keep LRU order
            if chunk == keep:
                continue
            use = self._schedule.next_use(chunk, self._step)
            if use > furthest:
                victim, furthest = chunk, use
        return victim

    def _make_room(self, needed: int, keep) -> None:
        while self._resident_bytes + needed > self.max_bytes:
            victim = self._victim(keep)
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
        # Names are created exclusively, so a file this run did not create is never
        # adopted, overwritten or (later) deleted as its own. A name becomes owned
        # only after this run created the file behind it.
        if os.path.lexists(path):
            raise SpillError(f"Accumulator spill file {path} already exists and was not written by this run")
        try:
            handle = open(tmp, "xb")
        except FileExistsError:
            raise SpillError(f"Accumulator spill file {tmp} already exists and was not written by this run") from None
        self._owned.add(tmp.name)
        with handle:
            handle.write(np.ascontiguousarray(probability).view(np.uint8))
            handle.write(np.ascontiguousarray(weight).view(np.uint8))
        os.replace(tmp, path)
        self._owned.add(path.name)
        self._owned.discard(tmp.name)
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
        self._owned.discard(path.name)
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
        # Only incomplete chunks remain here. Loading one may spill another, so loop until none is on disk.
        while self._spilled:
            chunk = min(self._spilled)
            self._buffers(chunk)
            self._flush(chunk)
        super().flush_remaining()
        if self._spilled or self.buffers:
            raise SpillError("Accumulator finished with unflushed chunks")

    def close(self) -> None:
        """Delete this run's files and its spill directory (also after errors and interruptions).

        Nothing is deleted until the directory is shown to still be this run's:
        its lock file must be the file this run holds open (where the file
        system reports file identity) and its marker must carry this run's
        token. Then only the file names this run created are deleted, never
        recursively, and the directory is removed only if nothing else is left.
        """

        if self._closed:
            return
        self._closed = True
        self.buffers.clear()
        self._spilled.clear()
        directory = self.spill_dir
        try:
            if _is_link_or_junction(directory) or not directory.is_dir():
                LOGGER.warning(
                    "Accumulator spill directory %s was replaced during the run; left untouched", directory
                )
                return
            if self._lock is None:
                directory.rmdir()  # created by this run but never locked: removed only if empty
                return
            if not self._owns(directory):
                LOGGER.warning(
                    "Accumulator spill directory %s can no longer be shown to belong to this run "
                    "(another run's lock or marker); left untouched", directory
                )
                return
            for name in sorted(self._owned):
                try:
                    (directory / name).unlink(missing_ok=True)
                except OSError as exc:
                    LOGGER.warning("Could not remove accumulator spill file %s: %s", directory / name, exc)
            self._owned.clear()
            (directory / MARKER).unlink(missing_ok=True)
            # Known limitation: between releasing the lock and deleting the lock file,
            # another process may open the lock file (for example a concurrent
            # --overwrite check). It then refuses (the marker is already gone), but on
            # Windows the lock file cannot be deleted, so a directory holding only
            # the lock file is left for manual removal. Nothing else is touched.
            self._lock.release()
            (directory / LOCK).unlink(missing_ok=True)
            directory.rmdir()
        except OSError as exc:
            LOGGER.warning("Could not remove accumulator spill directory %s: %s", directory, exc)
        finally:
            if self._lock is not None:
                self._lock.release()

    def _owns(self, directory: Path) -> bool:
        """Whether ``directory`` is still this run's: same lock file, and this run's marker (if written)."""

        same_lock = self._lock.is_file(directory / LOCK)
        if same_lock is False:
            return False
        marker = directory / MARKER
        if os.path.lexists(marker):
            return _marker_token(marker) == self._token
        # No marker: acceptable only if the lock proves the directory and no file was spilled
        # (the marker is written right after the lock, before any spill).
        return same_lock is True and not self._owned

    def summary(self) -> dict:
        return {**self.stats, "max_bytes": self.max_bytes}


def make_accumulator(args, plan, output, *, schedule_starts=None):
    """The accumulator for a run: capped and spilling with --accumulator-max-gb, else the plain one.

    ``schedule_starts`` are the patch starts in the order they will be added
    (default: ``plan.patches``, the order ``run_native_inference`` uses), for
    next-use eviction (the default with a cap; ``--accumulator-eviction lru``
    selects least-recently-used). A caller that adds patches in another order
    must pass that order; otherwise the accumulator detects the mismatch and
    falls back to least-recently-used, with identical output.
    """

    check_same_module(plan)
    max_bytes = validated_cap_bytes(args, plan)
    kwargs = dict(
        output=output,
        target_chunks=set(plan.target_chunks),
        contribution_counts=plan.contribution_counts,
        chunk_shape_zyx=plan.chunk_shape_zyx,
    )
    if max_bytes is None:
        return CheckedChunkAccumulator3D(**kwargs)
    # Default: next-use, since the run knows its patch order; 'lru' only if asked for.
    eviction = getattr(args, "accumulator_eviction", None) or "next-use"
    schedule = None
    if eviction == "next-use":
        if schedule_starts is None:
            schedule_starts = [(p.z0, p.y0, p.x0) for p in plan.patches]
        schedule = NextUseSchedule(
            schedule_starts, patch_size_zyx=plan.patch_size_zyx, chunk_shape_zyx=plan.chunk_shape_zyx,
            array_shape_zyx=plan.array_shape_zyx, target_chunks=kwargs["target_chunks"],
        )
        LOGGER.info(
            "Next-use eviction schedule: %d contributions, about %.1f MiB, built in %.2f s",
            schedule.contributions, schedule.nbytes / 2**20, schedule.build_seconds,
        )
    return SpillingChunkAccumulator3D(
        max_bytes=max_bytes, spill_dir=spill_dir_for(args), eviction=eviction,
        schedule=schedule, **kwargs,
    )
