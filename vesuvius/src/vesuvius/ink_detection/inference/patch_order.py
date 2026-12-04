"""Exact, memory-aware execution order for native 3D patch inference.

``ChunkAccumulator3D`` adds each patch's weighted probabilities into float32
chunk buffers in the order patches arrive, and keeps a chunk's buffers from its
first to its last contributing patch. In the planned lexicographic
``(z0, y0, x0)`` order that is about one full yx plane of chunks at a time.

Float32 addition is not associative, so an arbitrary reordering changes the
output. A reordering is exact when every pair of *overlapping* patches keeps its
lexicographic relative order: every patch adding to a voxel covers that voxel,
so all of them overlap pairwise, and the voxel then receives exactly the same
sequence of additions (probability sums and weight sums alike). Chunk
finalisation is unaffected because it happens after a chunk's last
contribution, whatever the order, and every patch still runs exactly once.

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
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

# (a, b, c) weights for iz, iy, ix. Validity is never assumed: each candidate
# is checked against the plan's overlapping pairs before it can be used.
CANDIDATE_KEYS: tuple[tuple[int, int, int], ...] = tuple(
    (a, b, 1)
    for b in (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)
    for a in sorted({b + 2, b + 4, 2 * b, 4 * b})
)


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
    # How many grid steps apart two overlapping starts can be, per axis.
    gaps = []
    for axis in range(3):
        values = axes[axis]
        reach = np.searchsorted(values, values + size[axis], side="left") - 1
        gaps.append(int((reach - np.arange(len(values))).max()))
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


class _Incidence:
    """Patch-to-target-chunk incidence of a plan, for fast peak replays."""

    def __init__(self, plan) -> None:
        starts = _starts(plan.patches)
        size = np.asarray(plan.patch_size_zyx, dtype=np.int64)
        chunk = np.asarray(plan.chunk_shape_zyx, dtype=np.int64)
        shape = np.asarray(plan.array_shape_zyx, dtype=np.int64)
        grid = -(-shape // chunk)
        lo = starts // chunk
        hi = (np.minimum(starts + size, shape) - 1) // chunk
        span = int((hi - lo).max()) + 1 if len(starts) else 0
        targets = np.zeros(int(np.prod(grid)), dtype=bool)
        target_ids = [((c.z * grid[1]) + c.y) * grid[2] + c.x for c in plan.target_chunks]
        targets[target_ids] = True
        patch_ids, chunk_ids = [], []
        for k in itertools.product(range(span), repeat=3):
            c = lo + np.asarray(k)
            ok = np.all(c <= hi, axis=1)
            linear = ((c[:, 0] * grid[1]) + c[:, 1]) * grid[2] + c[:, 2]
            ok &= targets[np.where(ok, linear, 0)]
            patch_ids.append(np.nonzero(ok)[0])
            chunk_ids.append(linear[ok])
        patch_ids = np.concatenate(patch_ids)
        chunk_ids = np.concatenate(chunk_ids)
        sort = np.argsort(chunk_ids, kind="stable")
        self.patch = patch_ids[sort]
        unique, self.starts_at, counts = np.unique(chunk_ids[sort], return_index=True, return_counts=True)
        self.counts = counts
        zyx = np.stack([unique // (grid[1] * grid[2]), (unique // grid[2]) % grid[1], unique % grid[2]], axis=1)
        extent = np.minimum(chunk, shape - zyx * chunk)
        # two float32 arrays (probability x weight, weight) per open chunk
        self.bytes = 2 * 4 * np.prod(extent, axis=1)
        self.chunk_zyx = zyx
        self.n_patches = len(starts)

    def matches(self, contribution_counts) -> bool:
        if len(self.counts) != len(contribution_counts):
            return False
        mine = {tuple(int(v) for v in z): int(n) for z, n in zip(self.chunk_zyx, self.counts)}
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
