"""Exact, memory-aware execution order for native 3D patch inference.

``ChunkAccumulator3D`` adds each patch's weighted probabilities into float32
chunk buffers in the order patches arrive, and keeps a chunk's buffers from its
first to its last contributing patch. In the planned lexicographic
``(z0, y0, x0)`` order that is about one full yx plane of chunks at a time.

Float32 addition is not associative, so an arbitrary reordering changes the
output. A reordering keeps the *accumulation* exact when every pair of
*overlapping* patches keeps its lexicographic relative order: every patch
adding to a voxel covers that voxel, so all of them overlap pairwise, and the
voxel then receives exactly the same sequence of additions (probability sums
and weight sums alike). Chunk finalisation is unaffected because it happens
after a chunk's last contribution, whatever the order, and every patch still
runs exactly once.

That guarantee assumes each patch's prediction is the same in either order. A
reordering also regroups patches into batches, and a model's output for one
patch can depend on its batch (kernel selection by batch size, multi-GPU
splitting), so the caller only reorders when every batch holds one patch
(see ``infer_full3d_tifxyz.choose_execution_order``).

``choose_patch_order`` tries orders ``a*iz + b*iy + c*ix`` over the patch-grid
indices (ties broken lexicographically), checks every overlapping pair of the
actual planned patches against each candidate, replays the plan to predict the
peak number of open chunks, and keeps the original order unless a verified
candidate predicts a strictly smaller peak. Orders like this pay off for
regions that are thin in z compared with their yx extent (z-ranges, slabs);
for cube-like or z-tall regions the original order is usually already best.
"""

from __future__ import annotations

import itertools
import sys
from array import array
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from math import prod as math_prod

# (a, b, c) weights for iz, iy, ix. Validity is never assumed: each candidate
# is checked against the plan's overlapping pairs before it can be used.
CANDIDATE_KEYS: tuple[tuple[int, int, int], ...] = tuple(
    (a, b, 1)
    for b in (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
    for a in sorted({b + 2, b + 4, 2 * b, 4 * b})
)
# Planning-memory and work limits for the overlapping-pair search. Ordinary
# plans are far below them (a whole scroll at the default overlap needs about
# 4.5e5 grid cells and 27-125 offsets); plans beyond them keep the planned order.
MAX_PAIR_GRID_CELLS = 2**27  # 1 GiB of int64 patch-grid indices
MAX_PAIR_OFFSETS = 4096


@dataclass(frozen=True)
class OrderChoice:
    """The execution order to use and what it is predicted to need."""

    order: tuple[int, ...] | None  # indices into plan.patches; None = planned order
    key: tuple[int, int, int] | None
    reason: str
    lex_peak_chunks: int
    lex_peak_bytes: int
    peak_chunks: int
    peak_bytes: int
    candidates_valid: int = 0
    candidates_checked: int = 0
    overlapping_pairs: int = 0
    details: dict = field(default_factory=dict, compare=False)


def _starts(patches) -> np.ndarray:
    return np.asarray([(p.z0, p.y0, p.x0) for p in patches], dtype=np.int64).reshape(-1, 3)


def _grid_indices(starts: np.ndarray):
    axes = [np.unique(starts[:, axis]) for axis in range(3)]
    index = np.stack([np.searchsorted(axes[axis], starts[:, axis]) for axis in range(3)], axis=1)
    return axes, index


def _neighbour_reach(axes, size: np.ndarray) -> list[int]:
    """How many grid steps apart two overlapping starts can be, per axis."""

    gaps = []
    for axis in range(3):
        values = axes[axis]
        reach = np.searchsorted(values, values + size[axis], side="left") - 1
        gaps.append(int((reach - np.arange(len(values))).max()))
    return gaps


def pair_search_size(patches: Sequence, patch_size_zyx: Sequence[int]) -> tuple[int, int]:
    """``(grid cells, neighbour offsets)`` the overlapping-pair search would use."""

    starts = _starts(patches)
    if len(starts) < 2:
        return 0, 0
    axes, _ = _grid_indices(starts)
    gaps = _neighbour_reach(axes, np.asarray(patch_size_zyx, dtype=np.int64))
    cells = int(np.prod([len(a) for a in axes], dtype=np.float64))
    return cells, int(np.prod([2 * g + 1 for g in gaps]))


def overlapping_pairs(patches: Sequence, patch_size_zyx: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(first, second)`` index arrays of every overlapping patch pair.

    ``first[k]`` is the lexicographically earlier patch of pair ``k``. Patches
    overlap when their starts differ by less than the patch size on every axis.
    Works for any start set, including clamped edge patches off the stride grid.
    """

    starts = _starts(patches)
    if len(starts) < 2:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    size = np.asarray(patch_size_zyx, dtype=np.int64)
    axes, index = _grid_indices(starts)
    gaps = _neighbour_reach(axes, size)
    grid = np.full([len(a) for a in axes], -1, dtype=np.int64)
    grid[index[:, 0], index[:, 1], index[:, 2]] = np.arange(len(starts))
    firsts, seconds = [], []
    for d in itertools.product(*(range(-g, g + 1) for g in gaps)):
        if d <= (0, 0, 0):  # keep lexicographically positive offsets only
            continue
        target = index + np.asarray(d)
        inside = np.all((target >= 0) & (target < np.asarray(grid.shape)), axis=1)
        q = np.nonzero(inside)[0]
        r = grid[target[inside, 0], target[inside, 1], target[inside, 2]]
        keep = r >= 0
        q, r = q[keep], r[keep]
        close = np.all(np.abs(starts[r] - starts[q]) < size, axis=1)
        firsts.append(q[close])
        seconds.append(r[close])
    first = np.concatenate(firsts) if firsts else np.zeros(0, np.int64)
    second = np.concatenate(seconds) if seconds else np.zeros(0, np.int64)
    return first, second


def order_is_exact(position: np.ndarray, first: np.ndarray, second: np.ndarray) -> bool:
    """True if every overlapping pair keeps its lexicographic order (``position`` = rank)."""

    return bool(np.all(position[first] < position[second]))


def _plan_module(plan):
    """The inference module whose ``chunks_overlapping_box`` and ``ChunkId`` built ``plan``.

    Taken from the plan's own class, so a command launched with ``python -m``
    (module loaded as ``__main__``) does not import a second copy of it.
    """

    module = sys.modules.get(type(plan).__module__)
    if module is None or not hasattr(module, "chunks_overlapping_box"):
        from vesuvius.ink_detection.inference import infer_full3d_tifxyz as module
    return module


class _Incidence:
    """Patch-to-target-chunk incidence of a plan, for fast peak replays.

    Built with the accumulator's own ``chunks_overlapping_box``, so it cannot
    disagree with which chunks a patch updates. Chunks are keyed by their
    linear index in the chunk grid.
    """

    def __init__(self, plan) -> None:
        module = _plan_module(plan)
        chunk_shape = tuple(int(v) for v in plan.chunk_shape_zyx)
        array_shape = tuple(int(v) for v in plan.array_shape_zyx)
        size = tuple(int(v) for v in plan.patch_size_zyx)
        grid = tuple(-(-array_shape[axis] // chunk_shape[axis]) for axis in range(3))
        self._grid = grid

        def key(chunk) -> int:
            return (int(chunk.z) * grid[1] + int(chunk.y)) * grid[2] + int(chunk.x)

        targets = {key(chunk) for chunk in plan.target_chunks}
        patch_ids, chunk_ids = array("q"), array("q")
        for index, patch in enumerate(plan.patches):
            start = (int(patch.z0), int(patch.y0), int(patch.x0))
            stop = tuple(start[axis] + size[axis] for axis in range(3))
            for chunk in module.chunks_overlapping_box(
                start, stop, chunk_shape_zyx=chunk_shape, array_shape_zyx=array_shape
            ):
                linear = key(chunk)
                if linear in targets:
                    patch_ids.append(index)
                    chunk_ids.append(linear)
        patch_ids = np.frombuffer(patch_ids, dtype=np.int64) if len(patch_ids) else np.zeros(0, np.int64)
        chunk_ids = np.frombuffer(chunk_ids, dtype=np.int64) if len(chunk_ids) else np.zeros(0, np.int64)
        sort = np.argsort(chunk_ids, kind="stable")
        self.patch = patch_ids[sort]
        unique, self.starts_at, counts = np.unique(chunk_ids[sort], return_index=True, return_counts=True)
        self.counts = counts
        self.chunk_zyx = np.stack(
            [unique // (grid[1] * grid[2]), (unique // grid[2]) % grid[1], unique % grid[2]], axis=1
        ).reshape(-1, 3)
        # two float32 arrays (probability x weight, weight) per open chunk
        nbytes = []
        for z, y, x in self.chunk_zyx.tolist():
            starts, stops = module.chunk_bounds(
                module.ChunkId(z, y, x), chunk_shape_zyx=chunk_shape, array_shape_zyx=array_shape
            )
            nbytes.append(2 * 4 * math_prod(stops[axis] - starts[axis] for axis in range(3)))
        self.bytes = np.asarray(nbytes, dtype=np.int64)
        self.n_patches = len(plan.patches)

    def matches(self, contribution_counts) -> bool:
        if len(self.counts) != len(contribution_counts):
            return False
        mine = {tuple(int(v) for v in zyx): int(n) for zyx, n in zip(self.chunk_zyx, self.counts)}
        return all(mine.get((c.z, c.y, c.x)) == n for c, n in contribution_counts.items())

    def peak(self, position: np.ndarray) -> tuple[int, int]:
        """Upper bound on open chunks and their bytes.

        A chunk counts as open from its first through its last contributing
        patch, inclusive, so chunks that the accumulator flushes part-way
        through a patch are still counted for that whole patch.
        """

        if not len(self.counts):
            return 0, 0
        ranks = position[self.patch]
        first = np.minimum.reduceat(ranks, self.starts_at)
        last = np.maximum.reduceat(ranks, self.starts_at)
        n = self.n_patches + 1
        chunks = np.zeros(n, np.int64)
        nbytes = np.zeros(n, np.int64)
        np.add.at(chunks, first, 1)
        np.add.at(chunks, last + 1, -1)
        np.add.at(nbytes, first, self.bytes)
        np.add.at(nbytes, last + 1, -self.bytes)
        return int(np.cumsum(chunks).max()), int(np.cumsum(nbytes).max())


def choose_patch_order(
    plan,
    *,
    candidates: Sequence[tuple[int, int, int]] = CANDIDATE_KEYS,
) -> OrderChoice:
    """Pick the exact execution order with the smallest predicted accumulator peak.

    Returns the planned (lexicographic) order unless a candidate passes the
    overlapping-pair check, covers every patch exactly once and predicts a
    strictly smaller peak of open-chunk bytes. Peaks are upper bounds (see
    ``_Incidence.peak``) on the accumulator's float32 buffers only, not on
    process memory.
    """

    patches = list(plan.patches)
    n = len(patches)
    if any(patches[i] >= patches[i + 1] for i in range(n - 1)):
        raise ValueError("plan.patches must be sorted and unique")
    incidence = _Incidence(plan)
    identity = np.arange(n)
    lex_chunks, lex_bytes = incidence.peak(identity)

    def keep_lex(reason, **extra):
        return OrderChoice(None, None, reason, lex_chunks, lex_bytes, lex_chunks, lex_bytes, **extra)

    if not incidence.matches(plan.contribution_counts):
        return keep_lex("patch/chunk incidence does not match the plan's contribution counts")
    if n < 3:
        return keep_lex("fewer than three patches")
    cells, offsets = pair_search_size(patches, plan.patch_size_zyx)
    if cells > MAX_PAIR_GRID_CELLS or offsets > MAX_PAIR_OFFSETS:
        return keep_lex(
            f"the overlapping-pair search would need {cells:,} grid cells and {offsets:,} offsets "
            f"(limits {MAX_PAIR_GRID_CELLS:,} and {MAX_PAIR_OFFSETS:,})"
        )
    first, second = overlapping_pairs(patches, plan.patch_size_zyx)
    if not order_is_exact(identity, first, second):  # the planned order itself must pass
        return keep_lex("overlap check failed on the planned order", overlapping_pairs=len(first))
    _, index = _grid_indices(_starts(patches))
    best = None
    valid = 0
    for key in candidates:
        value = index @ np.asarray(key, dtype=np.int64)
        order = np.lexsort((identity, value))  # by key, ties in planned order
        position = np.empty(n, np.int64)
        position[order] = identity
        if not order_is_exact(position, first, second):
            continue
        valid += 1
        chunks, nbytes = incidence.peak(position)
        if best is None or nbytes < best[2]:
            best = (key, order, nbytes, chunks)
    extra = dict(candidates_valid=valid, candidates_checked=len(candidates), overlapping_pairs=len(first))
    if best is None:
        return keep_lex("no candidate order preserves every overlapping pair", **extra)
    key, order, nbytes, chunks = best
    if nbytes >= lex_bytes:
        return keep_lex("no candidate predicts a smaller peak than the planned order", **extra)
    if not np.array_equal(np.sort(order), identity):  # every patch exactly once
        return keep_lex("candidate order is not a permutation", **extra)
    return OrderChoice(
        tuple(int(i) for i in order), tuple(key), "verified exact; smaller predicted peak",
        lex_chunks, lex_bytes, chunks, nbytes, **extra,
    )
