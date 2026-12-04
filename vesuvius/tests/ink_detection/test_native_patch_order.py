"""Exact memory-aware patch order for native 3D inference (--patch-order auto)."""

from __future__ import annotations

import itertools
import logging
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vc_reader.reader import ZarrReader, ZarrWriter, open_group

from vesuvius.ink_detection.inference import infer_full3d_tifxyz as native
from vesuvius.ink_detection.inference import patch_order


def _dense_plan(shape, *, chunk=16, patch=32, overlap=0.5, zrange=None, targets=None):
    chunk_zyx, patch_zyx = (chunk,) * 3, (patch,) * 3
    grid = [math.ceil(shape[axis] / chunk) for axis in range(3)]
    z0, z1 = zrange or (0, shape[0])
    if targets is None:
        targets = {
            native.ChunkId(z, y, x)
            for z in range(z0 // chunk, math.ceil(z1 / chunk))
            for y in range(grid[1])
            for x in range(grid[2])
        }
    stride = tuple(max(1, int(round(size * (1.0 - overlap)))) for size in patch_zyx)
    patches = native.build_patch_plan_for_chunks(
        target_chunks=targets, array_shape_zyx=shape, chunk_shape_zyx=chunk_zyx,
        patch_size_zyx=patch_zyx, stride_zyx=stride,
    )
    counts = native.compute_chunk_contribution_counts(
        patches, target_chunks=set(targets), array_shape_zyx=shape,
        chunk_shape_zyx=chunk_zyx, patch_size_zyx=patch_zyx,
    )
    return native.NativePlan(
        volume_path="memory://order", array_shape_zyx=tuple(shape), chunk_shape_zyx=chunk_zyx,
        occupied_chunks=frozenset(targets), expanded_chunks=frozenset(targets),
        target_chunks=frozenset(targets), patches=tuple(patches), contribution_counts=counts,
        patch_size_zyx=patch_zyx, stride_zyx=stride,
    )


_ORIGINAL_ADD_PATCH = native.ChunkAccumulator3D.add_patch

FIXTURES = {
    "thin": dict(shape=(64, 256, 256)),  # 4 chunks deep: a scaled 512-voxel z-range
    "odd-clamped": dict(shape=(70, 150, 170)),
    "overlap-0.25": dict(shape=(64, 128, 160), overlap=0.25),
    "overlap-0": dict(shape=(48, 96, 112), overlap=0.0),
    "z-range": dict(shape=(96, 128, 144), zrange=(40, 60)),
    "anisotropic-patch": dict(shape=(40, 200, 120), patch=24, chunk=16),
}


def _brute_pairs(plan):
    pts = list(plan.patches)
    size = plan.patch_size_zyx
    out = set()
    for i, j in itertools.combinations(range(len(pts)), 2):
        a, b = pts[i], pts[j]
        if all(abs((a.z0, a.y0, a.x0)[k] - (b.z0, b.y0, b.x0)[k]) < size[k] for k in range(3)):
            out.add((i, j))
    return out


class _Recording(native.ChunkAccumulator3D):
    """Unmodified accumulator that also records float32 values and the open-chunk peak."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.floats = {}
        self.peak = 0

    def _buffers(self, chunk):
        buffers = super()._buffers(chunk)
        self.peak = max(self.peak, len(self.buffers))
        return buffers

    def _flush(self, chunk):
        probability, weight = self.buffers[chunk]
        self.floats[chunk] = np.divide(
            probability, weight, out=np.zeros_like(probability), where=weight > 1e-6
        )
        super()._flush(chunk)


def _accumulate(plan, order, seed=0):
    rng = np.random.default_rng(seed)
    probabilities = {
        patch: (1.0 / (1.0 + np.exp(-rng.normal(0.0, 3.0, plan.patch_size_zyx)))).astype(np.float32)
        for patch in plan.patches
    }
    weights = native.create_importance_map(plan.patch_size_zyx, mode="gaussian")
    output = np.zeros(plan.array_shape_zyx, np.uint8)
    accumulator = _Recording(
        output=output, target_chunks=set(plan.target_chunks),
        contribution_counts=plan.contribution_counts, chunk_shape_zyx=plan.chunk_shape_zyx,
    )
    for index in order:
        patch = plan.patches[index]
        accumulator.add_patch(
            patch_start_zyx=(patch.z0, patch.y0, patch.x0),
            probabilities=probabilities[patch], weights=weights,
        )
    accumulator.flush_remaining()
    return output, accumulator


def _key_order(plan, key):
    _, index = patch_order._grid_indices(patch_order._starts(plan.patches))
    value = index @ np.asarray(key)
    return np.lexsort((np.arange(len(plan.patches)), value))


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_overlapping_pairs_match_brute_force(name):
    plan = _dense_plan(**FIXTURES[name])
    first, second = patch_order.overlapping_pairs(plan.patches, plan.patch_size_zyx)
    assert set(zip(first.tolist(), second.tolist())) == _brute_pairs(plan)


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_every_order_that_passes_the_check_is_bit_identical(name):
    plan = _dense_plan(**FIXTURES[name])
    lex = range(len(plan.patches))
    expected, reference = _accumulate(plan, lex)
    first, second = patch_order.overlapping_pairs(plan.patches, plan.patch_size_zyx)
    passed = failed = 0
    for key in patch_order.CANDIDATE_KEYS[::3] + ((4, 2, 1), (2, 1, 1), (3, 2, 1)):
        order = _key_order(plan, key)
        position = np.empty(len(order), np.int64)
        position[order] = np.arange(len(order))
        if not patch_order.order_is_exact(position, first, second):
            failed += 1
            continue
        passed += 1
        actual, got = _accumulate(plan, order)
        assert np.array_equal(actual, expected)
        assert reference.floats.keys() == got.floats.keys()
        for chunk, values in reference.floats.items():
            assert np.array_equal(values.view(np.uint32), got.floats[chunk].view(np.uint32))
    assert passed > 0


def test_pair_check_rejects_orders_that_change_float32_sums():
    plan = _dense_plan((70, 150, 170))  # clamped edge patches: index gaps of 2
    first, second = patch_order.overlapping_pairs(plan.patches, plan.patch_size_zyx)
    order = _key_order(plan, (4, 2, 1))
    position = np.empty(len(order), np.int64)
    position[order] = np.arange(len(order))
    assert not patch_order.order_is_exact(position, first, second)
    _, reference = _accumulate(plan, range(len(plan.patches)))
    _, reordered = _accumulate(plan, order)
    assert any(
        not np.array_equal(values.view(np.uint32), reordered.floats[chunk].view(np.uint32))
        for chunk, values in reference.floats.items()
    )


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_predicted_peak_matches_the_real_accumulator(name):
    plan = _dense_plan(**FIXTURES[name])
    choice = patch_order.choose_patch_order(plan)
    _, lex = _accumulate(plan, range(len(plan.patches)))
    # Upper bound: chunks that close during a patch are counted as open for all of it.
    per_patch = max(len(list(native.chunks_overlapping_box(
        (p.z0, p.y0, p.x0), tuple(v + s for v, s in zip((p.z0, p.y0, p.x0), plan.patch_size_zyx)),
        chunk_shape_zyx=plan.chunk_shape_zyx, array_shape_zyx=plan.array_shape_zyx))) for p in plan.patches)
    assert lex.peak <= choice.lex_peak_chunks <= lex.peak + per_patch
    if choice.order is not None:
        _, chosen = _accumulate(plan, choice.order)
        assert chosen.peak <= choice.peak_chunks <= chosen.peak + per_patch
        assert choice.peak_bytes < choice.lex_peak_bytes
        assert chosen.peak < lex.peak


def test_auto_order_is_a_permutation_and_reduces_thin_regions_only():
    thin = patch_order.choose_patch_order(_dense_plan((64, 512, 512)))
    assert thin.order is not None and sorted(thin.order) == list(range(len(thin.order)))
    assert thin.peak_chunks * 2 < thin.lex_peak_chunks
    cube = patch_order.choose_patch_order(_dense_plan((128, 128, 128)))
    assert cube.order is None and cube.peak_bytes == cube.lex_peak_bytes
    assert "smaller peak" in cube.reason


def test_sparse_targets_and_tiny_plans_fall_back_safely():
    targets = {native.ChunkId(0, 2, 3), native.ChunkId(1, 7, 1), native.ChunkId(0, 9, 9)}
    sparse = _dense_plan((32, 160, 160), targets=targets)
    choice = patch_order.choose_patch_order(sparse)
    _, lex = _accumulate(sparse, range(len(sparse.patches)))
    assert lex.peak <= choice.lex_peak_chunks
    single = _dense_plan((32, 32, 32))
    assert patch_order.choose_patch_order(single).order is None


def test_inconsistent_contribution_counts_keep_the_planned_order():
    plan = _dense_plan((32, 256, 256))
    counts = dict(plan.contribution_counts)
    counts[next(iter(counts))] += 1
    broken = native.NativePlan(**{**plan.__dict__, "contribution_counts": counts})
    choice = patch_order.choose_patch_order(broken)
    assert choice.order is None and "incidence" in choice.reason


def test_unsorted_plans_are_refused():
    plan = _dense_plan((32, 64, 64))
    shuffled = native.NativePlan(**{**plan.__dict__, "patches": tuple(reversed(plan.patches))})
    with pytest.raises(ValueError, match="sorted"):
        patch_order.choose_patch_order(shuffled)


def test_cli_option_defaults_to_lex():
    common = ["surface", "model.pth", "out.zarr"]
    assert native.parse_args(common).patch_order == "lex"
    assert native.parse_args([*common, "--patch-order", "auto"]).patch_order == "auto"
    with pytest.raises(SystemExit):
        native.parse_args([*common, "--patch-order", "wavefront"])


def _run_command(tmp_path, monkeypatch, plan, patch_order_mode, name, seen):
    from vesuvius.ink_detection.config import NormalizationConfig

    config = SimpleNamespace(data=SimpleNamespace(
        mode="full_3d", normalization=NormalizationConfig.from_value("none"),
        volume_auth_json=None, volume_cache_dir=None, volume_cache_max_gb=None,
    ))
    rng = np.random.default_rng(5)
    volume_path = tmp_path / "input.zarr"
    if not volume_path.exists():
        writer = ZarrWriter.create(volume_path, shape=plan.array_shape_zyx, chunks=plan.chunk_shape_zyx, dtype="uint8")
        writer[...] = rng.integers(0, 256, plan.array_shape_zyx, dtype=np.uint8)
    volume = ZarrReader.open(volume_path)

    class Model(torch.nn.Module):
        def forward(self, images):
            x = images[:, :1]
            return 6.0 * torch.sin(x * 12.9898 + x.roll(1, -1) * 4.1414) + 0.5 * x

    bundle = native.NativeModelBundle(model=Model(), device=torch.device("cpu"), amp_dtype=None)
    monkeypatch.setattr(native, "_plan_from_args", lambda args: (plan, object(), config))
    monkeypatch.setattr(native, "_load_native_model", lambda *args: bundle)
    monkeypatch.setattr(native, "_open_shared_volume", lambda *a, **k: volume)
    def recording_add(self, *, patch_start_zyx, **kwargs):
        seen.append(tuple(patch_start_zyx))
        return _ORIGINAL_ADD_PATCH(self, patch_start_zyx=patch_start_zyx, **kwargs)

    monkeypatch.setattr(native.ChunkAccumulator3D, "add_patch", recording_add)
    output = tmp_path / name
    args = SimpleNamespace(
        plan_only=False, checkpoint=tmp_path / "model.ckpt", tifxyz_dir=tmp_path, output_zarr=output,
        resolution="0", overwrite=False, blend_mode="gaussian", tta=False, tta_batch_size=None,
        batch_size=2, gpu_ids=[], num_workers=0, prefetch_factor=2, cache_dir=None,
        cache_max_gb=None, downsample_workers=1, patch_order=patch_order_mode,
    )
    assert native.run_command(args) == 0
    return output


def _stored_files(root):
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


def test_command_auto_order_writes_byte_identical_six_level_output(tmp_path, monkeypatch, caplog):
    plan = _dense_plan((64, 160, 192))
    lex_seen, auto_seen = [], []
    caplog.set_level(logging.INFO)
    lex = _run_command(tmp_path, monkeypatch, plan, "lex", "lex.zarr", lex_seen)
    assert "Patch order" not in caplog.text  # default: no search, no extra work
    auto = _run_command(tmp_path, monkeypatch, plan, "auto", "auto.zarr", auto_seen)
    assert "Patch order: key" in caplog.text and "predicted peak open chunks" in caplog.text
    assert lex_seen == [(p.z0, p.y0, p.x0) for p in plan.patches]
    assert sorted(auto_seen) == sorted(lex_seen) and auto_seen != lex_seen  # same patches, once each
    assert sorted(open_group(auto).array_keys()) == [str(level) for level in range(6)]
    lex_files, auto_files = _stored_files(lex), _stored_files(auto)
    data = {k: v for k, v in lex_files.items() if not k.endswith((".zattrs", ".zgroup"))}
    assert data and all(auto_files[k] == v for k, v in data.items())
    assert lex_files.keys() == auto_files.keys()
    assert np.asarray(open_group(lex)["0"]).any()


def test_plan_only_reports_the_prediction(tmp_path, monkeypatch, caplog):
    plan = _dense_plan((32, 160, 192))
    monkeypatch.setattr(native, "_plan_from_args", lambda args: (plan, object(), None))
    monkeypatch.setattr(native, "_load_native_model", lambda *a: pytest.fail("model loaded"))
    caplog.set_level(logging.INFO)
    args = SimpleNamespace(plan_only=True, patch_order="auto")
    assert native.run_command(args) == 0
    assert "predicted peak open chunks" in caplog.text
