"""RAM-capped native 3D accumulation with lossless disk spill (--accumulator-max-gb)."""

from __future__ import annotations

import dataclasses
import logging
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vc_reader.reader import ZarrReader, ZarrWriter, open_group

from vesuvius.ink_detection.inference import chunk_spill
from vesuvius.ink_detection.inference import infer_full3d_tifxyz as native

CHUNK_BYTES = 2 * 4 * 16**3  # probability + weight float32 for a 16^3 chunk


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
        volume_path="memory://spill", array_shape_zyx=tuple(shape), chunk_shape_zyx=chunk_zyx,
        occupied_chunks=frozenset(targets), expanded_chunks=frozenset(targets),
        target_chunks=frozenset(targets), patches=tuple(patches), contribution_counts=counts,
        patch_size_zyx=patch_zyx, stride_zyx=stride,
    )


FIXTURES = {
    "wide": dict(shape=(64, 96, 128)),
    "odd-clamped": dict(shape=(54, 90, 106)),
    "overlap-0.25": dict(shape=(64, 96, 112), overlap=0.25),
    "overlap-0": dict(shape=(48, 96, 112), overlap=0.0),
    "z-range": dict(shape=(96, 128, 144), zrange=(40, 60)),
    "sparse": dict(shape=(48, 160, 160), targets={
        native.ChunkId(0, 2, 3), native.ChunkId(1, 7, 1), native.ChunkId(2, 9, 9), native.ChunkId(1, 2, 4)}),
}


def _capture(cls):
    class Capturing(cls):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.floats = {}
            self.flush_order = []
            self.open_peak = 0

        def _buffers(self, chunk):
            buffers = super()._buffers(chunk)
            self.open_peak = max(self.open_peak, len(self.buffers) + len(getattr(self, "_spilled", ())))
            return buffers

        def _flush(self, chunk):
            probability, weight = self.buffers[chunk]
            self.floats[chunk] = (probability.copy(), weight.copy())
            self.flush_order.append(chunk)
            super()._flush(chunk)

    return Capturing


def _accumulate(plan, accumulator_cls=native.ChunkAccumulator3D, seed=0, order=None, **extra):
    rng = np.random.default_rng(seed)
    patches = plan.patches if order is None else [plan.patches[i] for i in order]
    weights = native.create_importance_map(plan.patch_size_zyx, mode="gaussian")
    output = np.zeros(plan.array_shape_zyx, np.uint8)
    accumulator = _capture(accumulator_cls)(
        output=output, target_chunks=set(plan.target_chunks),
        contribution_counts=plan.contribution_counts, chunk_shape_zyx=plan.chunk_shape_zyx, **extra,
    )
    try:
        for patch in patches:
            probabilities = (1.0 / (1.0 + np.exp(-rng.normal(0.0, 3.0, plan.patch_size_zyx)))).astype(np.float32)
            accumulator.add_patch(patch_start_zyx=(patch.z0, patch.y0, patch.x0),
                                  probabilities=probabilities, weights=weights)
        accumulator.flush_remaining()
    finally:
        if hasattr(accumulator, "close"):
            accumulator.close()
    return output, accumulator


def _assert_identical(reference, ref_out, candidate, out):
    assert np.array_equal(out, ref_out)
    assert candidate.flush_order == reference.flush_order
    for chunk, (probability, weight) in reference.floats.items():
        got_probability, got_weight = candidate.floats[chunk]
        assert np.array_equal(probability.view(np.uint32), got_probability.view(np.uint32))
        assert np.array_equal(weight.view(np.uint32), got_weight.view(np.uint32))


@pytest.mark.parametrize("name", sorted(FIXTURES))
@pytest.mark.parametrize("cap_chunks", [0.001, 3, 10**6])
def test_capped_accumulation_is_bit_identical(tmp_path, name, cap_chunks):
    plan = _dense_plan(**FIXTURES[name])
    ref_out, reference = _accumulate(plan)
    spill_dir = tmp_path / "spill"
    out, capped = _accumulate(
        plan, chunk_spill.SpillingChunkAccumulator3D,
        max_bytes=max(1, int(cap_chunks * CHUNK_BYTES)), spill_dir=spill_dir,
    )
    _assert_identical(reference, ref_out, capped, out)
    stats = capped.summary()
    assert stats["peak_resident_bytes"] <= max(capped.max_bytes, CHUNK_BYTES)
    if cap_chunks <= 3 and reference.open_peak > 3:
        assert stats["spill_writes"] > 0 and stats["spill_reads"] == stats["spill_writes"]
    if cap_chunks == 10**6:
        assert stats["spill_writes"] == 0
    assert not spill_dir.exists()


def test_resident_memory_stays_bounded_as_the_volume_widens(tmp_path):
    cap = 4 * CHUNK_BYTES
    rows = []
    for width in (64, 128, 192):
        plan = _dense_plan((48, width, width))
        _, reference = _accumulate(plan)
        out, capped = _accumulate(plan, chunk_spill.SpillingChunkAccumulator3D,
                                  max_bytes=cap, spill_dir=tmp_path / f"spill{width}")
        rows.append((reference.open_peak, capped.summary()["peak_resident_bytes"]))
    assert rows[0][0] < rows[1][0] < rows[2][0]  # uncapped peak grows with the yx footprint
    assert all(resident <= cap for _, resident in rows)  # capped residency does not


def test_predicted_peak_bounds_the_real_accumulator():
    for spec in FIXTURES.values():
        plan = _dense_plan(**spec)
        _, reference = _accumulate(plan)
        chunks, nbytes = chunk_spill.predict_open_chunk_peak(plan)
        assert reference.open_peak <= chunks and nbytes <= chunks * CHUNK_BYTES


class _Interrupt(Exception):
    pass


def _spill_then(tmp_path, damage):
    plan = _dense_plan((48, 160, 160))
    spill_dir = tmp_path / "spill"
    accumulator = chunk_spill.SpillingChunkAccumulator3D(
        output=np.zeros(plan.array_shape_zyx, np.uint8), target_chunks=set(plan.target_chunks),
        contribution_counts=plan.contribution_counts, chunk_shape_zyx=plan.chunk_shape_zyx,
        max_bytes=CHUNK_BYTES, spill_dir=spill_dir,
    )
    weights = native.create_importance_map(plan.patch_size_zyx, mode="gaussian")
    probabilities = np.full(plan.patch_size_zyx, 0.5, np.float32)
    damaged = False
    try:
        for patch in plan.patches:
            if accumulator._spilled and not damaged:
                chunk = next(iter(accumulator._spilled))
                damage(accumulator._path(chunk))
                damaged = True
            accumulator.add_patch(patch_start_zyx=(patch.z0, patch.y0, patch.x0),
                                  probabilities=probabilities, weights=weights)
        accumulator.flush_remaining()
    finally:
        accumulator.close()
    assert not spill_dir.exists()


@pytest.mark.parametrize("damage", [
    lambda path: path.write_bytes(path.read_bytes()[:-4]),  # truncated
    lambda path: path.write_bytes(b"\x01" + path.read_bytes()[1:]),  # corrupted
    lambda path: path.unlink(),  # missing
])
def test_damaged_spill_files_stop_the_run(tmp_path, damage):
    with pytest.raises(chunk_spill.SpillError):
        _spill_then(tmp_path, damage)


def test_full_spill_drive_stops_the_run(tmp_path, monkeypatch):
    real = chunk_spill.shutil.disk_usage
    monkeypatch.setattr(chunk_spill.shutil, "disk_usage",
                        lambda path: real(path)._replace(free=chunk_spill.SPILL_FREE_RESERVE_BYTES))
    with pytest.raises(chunk_spill.SpillError, match="full"):
        _spill_then(tmp_path, lambda path: None)


def test_failed_write_leaves_no_trusted_file_and_cleans_up(tmp_path, monkeypatch):
    real_replace = chunk_spill.os.replace

    def failing_replace(src, dst):
        raise OSError("simulated interrupted write")

    monkeypatch.setattr(chunk_spill.os, "replace", failing_replace)
    with pytest.raises(OSError, match="interrupted"):
        _spill_then(tmp_path, lambda path: None)
    monkeypatch.setattr(chunk_spill.os, "replace", real_replace)


def test_existing_spill_directory_is_refused(tmp_path):
    plan = _dense_plan((32, 64, 64))
    (tmp_path / "spill").mkdir()
    with pytest.raises(chunk_spill.SpillError, match="already exists"):
        chunk_spill.SpillingChunkAccumulator3D(
            output=np.zeros(plan.array_shape_zyx, np.uint8), target_chunks=set(plan.target_chunks),
            contribution_counts=plan.contribution_counts, chunk_shape_zyx=plan.chunk_shape_zyx,
            max_bytes=CHUNK_BYTES, spill_dir=tmp_path / "spill",
        )


def test_preflight_checks_stale_directories_and_free_space(tmp_path, monkeypatch, caplog):
    plan = _dense_plan((64, 96, 128))
    cap = 2 * CHUNK_BYTES
    args = SimpleNamespace(output_zarr=tmp_path / "out.zarr", accumulator_max_gb=cap / 2**30,
                           accumulator_spill_dir=None)
    assert chunk_spill.preflight(SimpleNamespace(accumulator_max_gb=None), plan) is None
    caplog.set_level(logging.INFO)
    result = chunk_spill.preflight(args, plan)
    assert result.spill_dir == tmp_path / "out.zarr.accum-spill"
    # Beyond the cap, plus two chunks of granularity and per-file overhead.
    assert result.spill_bound_bytes == (
        result.predicted_peak_bytes - cap + 2 * CHUNK_BYTES
        + (result.predicted_peak_chunks + 2) * chunk_spill.SPILL_FILE_OVERHEAD_BYTES
    )
    assert "not model, activations" in caplog.text
    stale = tmp_path / "out.zarr.accum-spill"
    stale.mkdir()
    with pytest.raises(chunk_spill.SpillError, match="already exists"):
        chunk_spill.preflight(args, plan)
    with pytest.raises(chunk_spill.SpillError, match="does not look like"):
        chunk_spill.preflight(args, plan, remove_stale=True)  # an empty unmarked folder is not ours
    assert stale.is_dir()
    stale.rmdir()
    _abandoned_spill_dir(stale, plan)
    assert any(stale.glob("*.f32"))
    chunk_spill.preflight(args, plan, remove_stale=True)
    assert not stale.exists()
    real = chunk_spill.shutil.disk_usage
    monkeypatch.setattr(chunk_spill.shutil, "disk_usage", lambda path: real(path)._replace(free=1024))
    with pytest.raises(chunk_spill.SpillError, match="Not enough free space"):
        chunk_spill.preflight(args, plan)


def test_cli_options():
    common = ["surface", "model.pth", "out.zarr"]
    args = native.parse_args(common)
    assert args.accumulator_max_gb is None and args.accumulator_spill_dir is None
    args = native.parse_args([*common, "--accumulator-max-gb", "2.5", "--accumulator-spill-dir", "D:/s"])
    assert args.accumulator_max_gb == 2.5
    for bad in (["--accumulator-max-gb", "0"], ["--accumulator-max-gb", "-1"], ["--accumulator-max-gb", "inf"],
                ["--accumulator-max-gb", "-inf"], ["--accumulator-max-gb", "nan"], ["--accumulator-spill-dir", "x"]):
        with pytest.raises(SystemExit):
            native.parse_args([*common, *bad])


def _install_fakes(setattr_, tmp_path, plan, *, fail_at=None, zero=False):
    """Replace checkpoint, model and volume loading with a tiny deterministic CPU model."""

    from vesuvius.ink_detection.config import NormalizationConfig

    config = SimpleNamespace(data=SimpleNamespace(
        mode="full_3d", normalization=NormalizationConfig.from_value("none"),
        volume_auth_json=None, volume_cache_dir=None, volume_cache_max_gb=None,
    ))
    volume_path = tmp_path / "input.zarr"
    if not volume_path.exists():
        writer = ZarrWriter.create(volume_path, shape=plan.array_shape_zyx, chunks=plan.chunk_shape_zyx, dtype="uint8")
        writer[...] = np.random.default_rng(5).integers(0, 256, plan.array_shape_zyx, dtype=np.uint8)
    volume = ZarrReader.open(volume_path)
    calls = {"n": 0}

    class Model(torch.nn.Module):
        def forward(self, images):
            calls["n"] += 1
            if fail_at is not None and calls["n"] == fail_at:
                raise KeyboardInterrupt
            x = images[:, :1]
            if zero:  # sigmoid(-100) rounds to 0 in uint8: a legitimate all-zero prediction
                return torch.full_like(x, -100.0)
            return 6.0 * torch.sin(x * 12.9898 + x.roll(1, -1) * 4.1414) + 0.5 * x

    bundle = native.NativeModelBundle(model=Model(), device=torch.device("cpu"), amp_dtype=None)
    setattr_(native, "_plan_from_args", lambda args: (plan, object(), config))
    setattr_(native, "_load_native_model", lambda *args: bundle)
    setattr_(native, "_open_shared_volume", lambda *a, **k: volume)


def _command(tmp_path, monkeypatch, plan, name, *, cap=None, fail_at=None, overwrite=False, eviction=None,
             zero=False):
    _install_fakes(monkeypatch.setattr, tmp_path, plan, fail_at=fail_at, zero=zero)
    args = SimpleNamespace(
        plan_only=False, checkpoint=tmp_path / "model.ckpt", tifxyz_dir=tmp_path, output_zarr=tmp_path / name,
        resolution="0", overwrite=overwrite, blend_mode="gaussian", tta=False, tta_batch_size=None,
        batch_size=2, gpu_ids=[], num_workers=0, prefetch_factor=2, cache_dir=None, cache_max_gb=None,
        downsample_workers=1, accumulator_max_gb=cap, accumulator_spill_dir=None,
        accumulator_eviction=eviction,
    )
    assert native.run_command(args) == 0
    return tmp_path / name


def _stored(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*"))
            if p.is_file() and p.name not in (".zattrs", ".zgroup")}


def test_command_with_a_tiny_cap_writes_byte_identical_six_levels(tmp_path, monkeypatch, caplog):
    plan = _dense_plan((64, 96, 128))
    plain = _command(tmp_path, monkeypatch, plan, "plain.zarr")
    caplog.set_level(logging.INFO)
    capped = _command(tmp_path, monkeypatch, plan, "capped.zarr", cap=2 * CHUNK_BYTES / 2**30)
    assert "'spill_writes': 0" not in caplog.text and "Accumulator spill:" in caplog.text
    assert sorted(open_group(capped).array_keys()) == [str(level) for level in range(6)]
    assert _stored(plain) == _stored(capped) and _stored(plain)
    assert not (tmp_path / "capped.zarr.accum-spill").exists()


def test_interrupted_command_cleans_up_and_a_rerun_matches(tmp_path, monkeypatch):
    plan = _dense_plan((64, 96, 128))
    plain = _command(tmp_path, monkeypatch, plan, "plain.zarr")
    cap = 2 * CHUNK_BYTES / 2**30
    with pytest.raises(KeyboardInterrupt):
        _command(tmp_path, monkeypatch, plan, "capped.zarr", cap=cap, fail_at=20)
    assert not (tmp_path / "capped.zarr.accum-spill").exists()
    rerun = _command(tmp_path, monkeypatch, plan, "capped.zarr", cap=cap, overwrite=True)
    assert _stored(plain) == _stored(rerun)


def test_stale_spill_directory_blocks_a_new_run_before_output_is_created(tmp_path, monkeypatch):
    plan = _dense_plan((32, 64, 64))
    (tmp_path / "out.zarr.accum-spill").mkdir()
    with pytest.raises(chunk_spill.SpillError):
        _command(tmp_path, monkeypatch, plan, "out.zarr", cap=0.001)
    assert not (tmp_path / "out.zarr").exists()


# --- next-use eviction --------------------------------------------------------------


def _schedule(plan, order=None):
    patches = plan.patches if order is None else [plan.patches[i] for i in order]
    return chunk_spill.NextUseSchedule(
        [(p.z0, p.y0, p.x0) for p in patches], patch_size_zyx=plan.patch_size_zyx,
        chunk_shape_zyx=plan.chunk_shape_zyx, array_shape_zyx=plan.array_shape_zyx,
        target_chunks=plan.target_chunks,
    )


def _wavefront(plan, key=(6, 4, 1)):
    starts = np.asarray([(p.z0, p.y0, p.x0) for p in plan.patches])
    index = np.stack([np.searchsorted(np.unique(starts[:, a]), starts[:, a]) for a in range(3)], axis=1)
    return list(np.lexsort((np.arange(len(starts)), index @ np.asarray(key))))


def test_schedule_matches_brute_force_next_use():
    plan = _dense_plan(**FIXTURES["odd-clamped"])
    order = _wavefront(plan)
    schedule = _schedule(plan, order)
    uses = {}
    for step, i in enumerate(order):
        p = plan.patches[i]
        start = (p.z0, p.y0, p.x0)
        stop = tuple(start[a] + plan.patch_size_zyx[a] for a in range(3))
        for chunk in native.chunks_overlapping_box(start, stop, chunk_shape_zyx=plan.chunk_shape_zyx,
                                                   array_shape_zyx=plan.array_shape_zyx):
            if chunk in plan.target_chunks:
                uses.setdefault(chunk, []).append(step)
    assert schedule.contributions == sum(map(len, uses.values()))
    for step in range(0, len(order) + 1, 3):  # monotonic queries, as the accumulator makes them
        for chunk, steps in sorted(uses.items()):
            expected = next((s for s in steps if s >= step), schedule.NEVER)
            assert schedule.next_use(chunk, step) == expected
    assert {len(v) for v in uses.values()} and all(
        len(uses[c]) == plan.contribution_counts[c] for c in uses)


@pytest.mark.parametrize("name", sorted(FIXTURES))
@pytest.mark.parametrize("cap_chunks", [3])
@pytest.mark.parametrize("ordering", ["planned", "wavefront"])
def test_next_use_eviction_is_bit_identical_and_spills_no_more(tmp_path, name, cap_chunks, ordering):
    plan = _dense_plan(**FIXTURES[name])
    order = None if ordering == "planned" else _wavefront(plan)
    ref_out, reference = _accumulate(plan, order=order)
    results = {}
    for eviction in ("lru", "next-use"):
        out, capped = _accumulate(
            plan, chunk_spill.SpillingChunkAccumulator3D, order=order,
            max_bytes=max(1, int(cap_chunks * CHUNK_BYTES)), spill_dir=tmp_path / eviction,
            eviction=eviction, schedule=_schedule(plan, order) if eviction == "next-use" else None,
        )
        _assert_identical(reference, ref_out, capped, out)
        assert not capped.summary()["schedule_fallback"]
        results[eviction] = capped.summary()
    assert results["next-use"]["spill_writes"] <= results["lru"]["spill_writes"]
    assert results["next-use"]["schedule_bytes"] > 0


def test_next_use_reduces_the_wavefront_thrash(tmp_path):
    """LRU thrashes when the cap is below the open set of a wavefront order; next-use spills less."""
    plan = _dense_plan((32, 256, 256))
    order = _wavefront(plan, key=(34, 32, 1))
    stats = {}
    for eviction in ("lru", "next-use"):
        _, capped = _accumulate(
            plan, chunk_spill.SpillingChunkAccumulator3D, order=order, max_bytes=20 * CHUNK_BYTES,
            spill_dir=tmp_path / eviction, eviction=eviction,
            schedule=_schedule(plan, order) if eviction == "next-use" else None,
        )
        stats[eviction] = capped.summary()["spill_writes"]
    assert stats["next-use"] < 0.6 * stats["lru"], stats


def test_schedule_mismatch_falls_back_to_lru_without_changing_values(tmp_path, caplog):
    plan = _dense_plan(**FIXTURES["wide"])
    ref_out, reference = _accumulate(plan)
    wrong = _schedule(plan, _wavefront(plan))  # a different order than the one executed
    out, capped = _accumulate(plan, chunk_spill.SpillingChunkAccumulator3D, max_bytes=2 * CHUNK_BYTES,
                              spill_dir=tmp_path / "s", eviction="next-use", schedule=wrong)
    _assert_identical(reference, ref_out, capped, out)
    assert capped.summary()["schedule_fallback"] and "eviction schedule" in caplog.text


def test_next_use_needs_a_schedule_and_a_cap(tmp_path):
    plan = _dense_plan((32, 64, 64))
    with pytest.raises(ValueError):
        chunk_spill.SpillingChunkAccumulator3D(
            output=np.zeros(plan.array_shape_zyx, np.uint8), target_chunks=set(plan.target_chunks),
            contribution_counts=plan.contribution_counts, chunk_shape_zyx=plan.chunk_shape_zyx,
            max_bytes=CHUNK_BYTES, spill_dir=tmp_path / "s", eviction="next-use",
        )
    common = ["surface", "model.pth", "out.zarr"]
    assert native.parse_args(common).accumulator_eviction is None
    for policy in ("next-use", "lru"):
        with pytest.raises(SystemExit):
            native.parse_args([*common, "--accumulator-eviction", policy])
        assert native.parse_args([*common, "--accumulator-max-gb", "1", "--accumulator-eviction", policy])


def test_next_use_is_the_default_with_a_cap_and_lru_stays_selectable(tmp_path):
    plan = _dense_plan((32, 64, 64))
    output = np.zeros(plan.array_shape_zyx, np.uint8)
    base = dict(output_zarr=tmp_path / "o.zarr", accumulator_spill_dir=None, accumulator_max_gb=1.0)
    default = chunk_spill.make_accumulator(SimpleNamespace(**base), plan, output)
    assert default.summary()["eviction"] == "next-use" and default.summary()["schedule_bytes"] > 0
    default.close()
    explicit = chunk_spill.make_accumulator(SimpleNamespace(**base, accumulator_eviction="lru"), plan, output)
    assert explicit.summary()["eviction"] == "lru" and explicit.summary()["schedule_bytes"] == 0
    explicit.close()
    uncapped = chunk_spill.make_accumulator(SimpleNamespace(**{**base, "accumulator_max_gb": None}), plan, output)
    # No cap: the upstream accumulator plus completion tracking; no schedule, no spill.
    assert type(uncapped) is chunk_spill.CheckedChunkAccumulator3D and not hasattr(uncapped, "_schedule")
    for name in FIXTURES:
        fixture = _dense_plan(**FIXTURES[name])
        plain, _ = _accumulate(fixture)
        checked, accumulator = _accumulate(fixture, chunk_spill.CheckedChunkAccumulator3D)
        assert np.array_equal(plain, checked), name
        accumulator.check_complete()


def test_command_with_next_use_eviction_writes_byte_identical_six_levels(tmp_path, monkeypatch, caplog):
    plan = _dense_plan((64, 96, 128))
    plain = _command(tmp_path, monkeypatch, plan, "plain.zarr")
    caplog.set_level(logging.INFO)
    capped = _command(tmp_path, monkeypatch, plan, "next.zarr", cap=2 * CHUNK_BYTES / 2**30)  # default policy
    assert "Next-use eviction schedule" in caplog.text and "'eviction': 'next-use'" in caplog.text
    assert "'schedule_fallback': False" in caplog.text
    assert _stored(plain) == _stored(capped) and _stored(plain)
    caplog.clear()
    lru = _command(tmp_path, monkeypatch, plan, "lru.zarr", cap=2 * CHUNK_BYTES / 2**30, eviction="lru")
    assert "'eviction': 'lru'" in caplog.text and "Next-use eviction schedule" not in caplog.text
    assert _stored(plain) == _stored(lru)


# --- launched like `python -m` (a fresh __main__ copy of the module), in a subprocess -------
# Regression for an owner verification run (5 Dec 2026): `python -m ...infer_full3d_tifxyz` loaded
# the module twice (as __main__ and via chunk_spill's import). The two copies' ChunkId classes
# never compare equal, so every contribution was skipped and an empty output exited 0.

_LAUNCHER = """
import importlib.util, runpy, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("spill_tests_launch", sys.argv[1])
tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tests)
tmp, name, cap = Path(sys.argv[2]), sys.argv[3], sys.argv[4]
tests._install_fakes(setattr, tmp, tests._launch_plan())
sys.argv = ["infer_full3d_tifxyz", str(tmp), str(tmp / "model.ckpt"), str(tmp / name),
            "--batch-size", "2", "--num-workers", "0", *([] if cap == "none" else ["--accumulator-max-gb", cap])]
# What `python -m` does: run the module's code as a new __main__ module.
runpy.run_module("vesuvius.ink_detection.inference.infer_full3d_tifxyz", run_name="__main__", alter_sys=True)
"""


def _launch_plan():
    return _dense_plan((64, 96, 128))


def _launch(tmp_path, name, cap):
    import os
    import subprocess
    import sys

    launcher = tmp_path / "launch.py"
    launcher.write_text(_LAUNCHER, encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(launcher), __file__, str(tmp_path), name, "none" if cap is None else repr(cap)],
        capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, timeout=600,
    )
    return result, tmp_path / name


@pytest.mark.parametrize("cap", [None, 2 * CHUNK_BYTES / 2**30], ids=["uncapped", "capped"])
def test_module_launched_as_main_in_a_subprocess_writes_the_same_output(tmp_path, monkeypatch, cap):
    plan = _launch_plan()
    reference = _command(tmp_path, monkeypatch, plan, "in_process.zarr")
    result, launched = _launch(tmp_path, "launched.zarr", cap)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    assert _stored(launched) == _stored(reference) and _stored(reference)
    if cap is not None:
        log = result.stdout + result.stderr
        assert "Predicted peak open chunks=0 " not in log and "'spill_writes': 0," not in log
        assert "'schedule_fallback': False" in log


def _second_module_copy():
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("_tifxyz_second_copy", native.__file__)
    copy = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = copy  # dataclasses need the module registered while it executes
    try:
        spec.loader.exec_module(copy)
    finally:
        del sys.modules[spec.name]
    return copy


def test_chunk_ids_from_a_second_module_copy_are_refused_before_any_work(tmp_path):
    copy = _second_module_copy()
    assert copy.ChunkId(0, 0, 0) != native.ChunkId(0, 0, 0)  # the failure mode itself
    plan = _dense_plan((32, 64, 64))
    foreign = plan._replace(target_chunks=frozenset(copy.ChunkId(c.z, c.y, c.x) for c in plan.target_chunks)) \
        if hasattr(plan, "_replace") else dataclasses.replace(
            plan, target_chunks=frozenset(copy.ChunkId(c.z, c.y, c.x) for c in plan.target_chunks))
    output = np.zeros(plan.array_shape_zyx, np.uint8)
    for cap in (None, 0.001):
        args = SimpleNamespace(accumulator_max_gb=cap, accumulator_spill_dir=None, accumulator_eviction=None,
                               output_zarr=tmp_path / "out.zarr")
        with pytest.raises(chunk_spill.SpillError, match="loaded twice"):
            chunk_spill.preflight(args, foreign)
        with pytest.raises(chunk_spill.SpillError, match="loaded twice"):
            chunk_spill.make_accumulator(args, foreign, output)
    chunk_spill.check_same_module(plan)  # the normal case passes


@pytest.mark.parametrize("cap", [None, 2 * CHUNK_BYTES / 2**30], ids=["uncapped", "capped"])
def test_missing_contributions_fail_the_run(tmp_path, monkeypatch, cap):
    plan = _dense_plan((64, 96, 128))
    first = min(plan.contribution_counts)
    counts = {**plan.contribution_counts, first: plan.contribution_counts[first] + 1}  # one never arrives
    broken = dataclasses.replace(plan, contribution_counts=counts)
    with pytest.raises(RuntimeError, match="1 of .* target chunks missing contributions"):
        _command(tmp_path, monkeypatch, broken, "broken.zarr", cap=cap)
    assert not (tmp_path / "broken.zarr.accum-spill").exists()


@pytest.mark.parametrize("cap", [None, 2 * CHUNK_BYTES / 2**30], ids=["uncapped", "capped"])
def test_all_zero_predictions_are_complete_not_missing(tmp_path, monkeypatch, cap):
    plan = _dense_plan((64, 96, 128))
    out = _command(tmp_path, monkeypatch, plan, "zero.zarr", cap=cap, zero=True)
    level0 = ZarrReader.open(out / "0")[...]
    assert level0.shape == plan.array_shape_zyx and not level0.any()


@pytest.mark.parametrize("cls_cap", [None, 3], ids=["checked", "spilling"])
def test_completion_is_tracked_from_contributions(tmp_path, cls_cap):
    plan = _dense_plan((64, 96, 128))
    kwargs = dict(output=np.zeros(plan.array_shape_zyx, np.uint8), target_chunks=set(plan.target_chunks),
                  contribution_counts=plan.contribution_counts, chunk_shape_zyx=plan.chunk_shape_zyx)
    if cls_cap is None:
        accumulator = chunk_spill.CheckedChunkAccumulator3D(**kwargs)
    else:
        accumulator = chunk_spill.SpillingChunkAccumulator3D(
            max_bytes=cls_cap * CHUNK_BYTES, spill_dir=tmp_path / "spill", **kwargs)
    weights = np.ones(plan.patch_size_zyx, np.float32)
    try:
        for patch in plan.patches[:-1]:  # the last patch never arrives
            accumulator.add_patch(patch_start_zyx=(patch.z0, patch.y0, patch.x0),
                                  probabilities=np.zeros(plan.patch_size_zyx, np.float32), weights=weights)
        accumulator.flush_remaining()
        assert accumulator.incomplete_chunks
        with pytest.raises(RuntimeError, match="missing contributions"):
            accumulator.check_complete()
    finally:
        getattr(accumulator, "close", lambda: None)()


# --- spill directory ownership (Phase 8B) ----------------------------------------
# Every test below works only inside pytest's tmp_path.


def _abandoned_spill_dir(path, plan):
    """What a killed run leaves: marker, lock file and spill files, with the lock released."""

    accumulator = chunk_spill.SpillingChunkAccumulator3D(
        output=np.zeros(plan.array_shape_zyx, np.uint8), target_chunks=set(plan.target_chunks),
        contribution_counts=plan.contribution_counts, chunk_shape_zyx=plan.chunk_shape_zyx,
        max_bytes=CHUNK_BYTES, spill_dir=path,
    )
    weights = np.ones(plan.patch_size_zyx, np.float32)
    for patch in plan.patches:
        accumulator.add_patch(patch_start_zyx=(patch.z0, patch.y0, patch.x0),
                              probabilities=np.full(plan.patch_size_zyx, 0.5, np.float32), weights=weights)
        if accumulator.stats["spill_writes"] >= 3:
            break
    accumulator._lock.release()  # the operating system releases it when a process dies
    accumulator._closed = True  # and a killed process never cleans up
    return path


def _snapshot(root):
    def content(path):
        if not path.is_file():
            return None
        if path.name == chunk_spill.LOCK:  # a held lock cannot be read on Windows; it is empty
            return path.stat().st_size
        return path.read_bytes()

    return {p.relative_to(root).as_posix(): content(p) for p in sorted(root.rglob("*"))}


def _args(tmp_path, spill_dir, **extra):
    return SimpleNamespace(output_zarr=tmp_path / "out.zarr", accumulator_max_gb=0.001,
                           accumulator_spill_dir=spill_dir, **extra)


def _corrupt_marker(text):
    return lambda d: (d / chunk_spill.MARKER).write_text(text, encoding="utf-8")


@pytest.mark.parametrize("make", [
    pytest.param(lambda d: (d.mkdir(), (d / "photo.jpg").write_bytes(b"x"), (d / "sub").mkdir(),
                            (d / "sub" / "notes.txt").write_text("keep")), id="unrelated-folder"),
    pytest.param(lambda d: (d / "photo.jpg").write_bytes(b"x"), id="marker-plus-foreign-file"),
    pytest.param(lambda d: (d / "sub").mkdir(), id="marker-plus-subfolder"),
    pytest.param(lambda d: (d / "1_2_3.f32" / "x").parent.mkdir(), id="folder-named-like-a-spill-file"),
    pytest.param(lambda d: (d / chunk_spill.LOCK).unlink(), id="no-lock-file"),
    pytest.param(lambda d: (d / chunk_spill.MARKER).unlink(), id="no-marker"),
    pytest.param(_corrupt_marker("pid 1234\n"), id="old-or-foreign-marker"),
    pytest.param(_corrupt_marker(chunk_spill.MARKER_FORMAT + "\ntoken abc\npid 1\nhost h\ncreated t\n"),
                 id="malformed-token"),
    pytest.param(_corrupt_marker(chunk_spill.MARKER_FORMAT + "\ntoken " + "a" * 32 + "\ntoken " + "b" * 32
                                 + "\npid 1\nhost h\ncreated t\n"), id="ambiguous-duplicate-token"),
    pytest.param(_corrupt_marker(chunk_spill.MARKER_FORMAT + "\n" + "x" * 5000), id="oversized-marker"),
])
def test_overwrite_never_removes_a_folder_it_cannot_prove_is_a_stale_spill_dir(tmp_path, make):
    plan = _dense_plan((32, 64, 64))
    spill = tmp_path / "spill"
    try:
        make(spill)  # the unrelated-folder case builds the folder itself
    except FileNotFoundError:
        _abandoned_spill_dir(spill, plan)
        make(spill)
    before = _snapshot(spill)
    with pytest.raises(chunk_spill.SpillError):
        chunk_spill.preflight(_args(tmp_path, spill), plan, remove_stale=True)
    assert _snapshot(spill) == before


def test_a_live_runs_spill_dir_is_never_removed_even_with_overwrite(tmp_path):
    plan = _dense_plan((32, 64, 64))
    spill = tmp_path / "spill"
    live = chunk_spill.SpillingChunkAccumulator3D(
        output=np.zeros(plan.array_shape_zyx, np.uint8), target_chunks=set(plan.target_chunks),
        contribution_counts=plan.contribution_counts, chunk_shape_zyx=plan.chunk_shape_zyx,
        max_bytes=CHUNK_BYTES, spill_dir=spill,
    )
    try:
        before = _snapshot(spill)
        with pytest.raises(chunk_spill.SpillError, match="in use"):
            chunk_spill.preflight(_args(tmp_path, spill), plan, remove_stale=True)
        assert _snapshot(spill) == before
    finally:
        live.close()
    assert not spill.exists()


def test_close_removes_only_this_runs_files(tmp_path, caplog):
    plan = _dense_plan((32, 64, 64))
    spill = tmp_path / "spill"
    out = np.zeros(plan.array_shape_zyx, np.uint8)
    accumulator = chunk_spill.SpillingChunkAccumulator3D(
        output=out, target_chunks=set(plan.target_chunks), contribution_counts=plan.contribution_counts,
        chunk_shape_zyx=plan.chunk_shape_zyx, max_bytes=CHUNK_BYTES, spill_dir=spill,
    )
    weights = np.ones(plan.patch_size_zyx, np.float32)
    for patch in plan.patches[:6]:
        accumulator.add_patch(patch_start_zyx=(patch.z0, patch.y0, patch.x0),
                              probabilities=np.full(plan.patch_size_zyx, 0.5, np.float32), weights=weights)
    assert any(spill.glob("*.f32"))
    (spill / "added_by_someone_else.txt").write_text("keep me")
    (spill / "9_9_9.f32").write_bytes(b"not written by this run")
    accumulator.close()
    assert sorted(p.name for p in spill.iterdir()) == ["9_9_9.f32", "added_by_someone_else.txt"]
    assert (spill / "added_by_someone_else.txt").read_text() == "keep me"


def test_close_keeps_a_folder_whose_marker_belongs_to_another_run(tmp_path):
    plan = _dense_plan((32, 64, 64))
    spill = tmp_path / "spill"
    accumulator = chunk_spill.SpillingChunkAccumulator3D(
        output=np.zeros(plan.array_shape_zyx, np.uint8), target_chunks=set(plan.target_chunks),
        contribution_counts=plan.contribution_counts, chunk_shape_zyx=plan.chunk_shape_zyx,
        max_bytes=CHUNK_BYTES, spill_dir=spill,
    )
    other = chunk_spill.MARKER_FORMAT + "\ntoken " + "c" * 32 + "\npid 1\nhost h\ncreated t\n"
    (spill / chunk_spill.MARKER).write_text(other, encoding="utf-8")
    accumulator.close()
    assert (spill / chunk_spill.MARKER).read_text(encoding="utf-8") == other


def _spilling_run(spill, plan, patches=6):
    accumulator = chunk_spill.SpillingChunkAccumulator3D(
        output=np.zeros(plan.array_shape_zyx, np.uint8), target_chunks=set(plan.target_chunks),
        contribution_counts=plan.contribution_counts, chunk_shape_zyx=plan.chunk_shape_zyx,
        max_bytes=CHUNK_BYTES, spill_dir=spill,
    )
    weights = np.ones(plan.patch_size_zyx, np.float32)
    for patch in plan.patches[:patches]:
        accumulator.add_patch(patch_start_zyx=(patch.z0, patch.y0, patch.x0),
                              probabilities=np.full(plan.patch_size_zyx, 0.5, np.float32), weights=weights)
    return accumulator


@pytest.mark.parametrize("identity", ["lock identity", "marker only", "copied marker"])
def test_close_never_deletes_another_runs_spill_files_when_its_path_leads_elsewhere(tmp_path, monkeypatch, identity):
    # Run A's spill path comes to lead to run B's spill directory (on POSIX a live run's
    # directory can be moved or deleted and the path reused). Both runs spill chunks with
    # the same file names. A must leave every one of B's files and its marker untouched.
    plan = _dense_plan((32, 64, 64))
    run_a = _spilling_run(tmp_path / "a" / "spill", plan)
    run_b = _spilling_run(tmp_path / "b" / "spill", plan)
    shared = {p.name for p in run_a.spill_dir.glob("*.f32")} & {p.name for p in run_b.spill_dir.glob("*.f32")}
    assert shared  # the collision that made the old close() delete B's files
    if identity == "marker only":  # a file system that reports no file identity
        monkeypatch.setattr(chunk_spill._RunLock, "is_file", lambda self, path: None)
    if identity == "copied marker":  # a copied marker must not outweigh the lock identity
        (run_b.spill_dir / chunk_spill.MARKER).write_bytes((run_a.spill_dir / chunk_spill.MARKER).read_bytes())
    before = _snapshot(run_b.spill_dir)
    run_a.spill_dir = run_b.spill_dir
    run_a.close()
    assert _snapshot(run_b.spill_dir) == before
    monkeypatch.undo()
    if identity == "copied marker":
        run_b._lock.release()  # B's marker was overwritten above, so B rightly refuses to clean up
    else:
        run_b.close()
        assert not run_b.spill_dir.exists()


@pytest.mark.parametrize("kind", ["symlink", "junction"])
@pytest.mark.parametrize("store", ["output", "input volume"])
def test_spill_dirs_reaching_a_store_through_a_linked_parent_are_refused(tmp_path, kind, store):
    plan = dataclasses.replace(_dense_plan((32, 64, 64)), volume_path=str(tmp_path / "in" / "volume.zarr"))
    target = tmp_path / "data" / "out.zarr" if store == "output" else tmp_path / "in" / "volume.zarr"
    target.mkdir(parents=True)
    (target / "keep.txt").write_text("keep")
    link = tmp_path / "alias"
    _make_link(link, target, kind)
    try:
        before = _snapshot(target)
        args = SimpleNamespace(output_zarr=tmp_path / "data" / "out.zarr", accumulator_max_gb=0.001,
                               accumulator_spill_dir=link / "spill", checkpoint=None, tifxyz_dir=None)
        with pytest.raises(chunk_spill.SpillError, match="inside the"):
            chunk_spill.preflight(args, plan, remove_stale=True)
        assert _snapshot(target) == before
    finally:
        os.rmdir(link) if os.name == "nt" else os.unlink(link)  # removes the link, never its target


@pytest.mark.parametrize("planted", [".tmp", ".f32"])
def test_a_foreign_file_at_a_spill_name_is_never_adopted_overwritten_or_deleted(tmp_path, planted):
    plan = _dense_plan((32, 64, 64))
    spill = tmp_path / "spill"
    accumulator = _spilling_run(spill, plan, patches=2)
    victim = next(iter(accumulator.buffers))
    foreign = spill / f"{victim.z}_{victim.y}_{victim.x}{planted}"
    foreign.write_bytes(b"not written by this run")
    with pytest.raises(chunk_spill.SpillError, match="not written by this run"):
        accumulator._spill(victim)
    assert foreign.name not in accumulator._owned
    accumulator.close()
    assert foreign.read_bytes() == b"not written by this run"
    assert sorted(p.name for p in spill.iterdir()) == [foreign.name]  # only the foreign file is left


@pytest.mark.parametrize("where", ["output-parent", "output", "inside-output", "checkpoint-parent", "segment",
                                   "inside-input-volume", "input-volume-parent"])
def test_spill_dirs_overlapping_inputs_or_output_are_refused(tmp_path, where):
    plan = dataclasses.replace(_dense_plan((32, 64, 64)), volume_path=str(tmp_path / "in" / "volume.zarr"))
    data = tmp_path / "data"
    spill = {
        "output-parent": data, "output": data / "out.zarr", "inside-output": data / "out.zarr" / "s",
        "checkpoint-parent": tmp_path / "models", "segment": tmp_path / "seg",
        "inside-input-volume": tmp_path / "in" / "volume.zarr" / "s", "input-volume-parent": tmp_path / "in",
    }[where]
    args = SimpleNamespace(output_zarr=data / "out.zarr", accumulator_max_gb=0.001, accumulator_spill_dir=spill,
                           checkpoint=tmp_path / "models" / "m.pth", tifxyz_dir=tmp_path / "seg")
    for directory in (data, tmp_path / "models", tmp_path / "seg", tmp_path / "in" / "volume.zarr"):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "keep.txt").write_text("keep")
    before = _snapshot(tmp_path)
    for remove_stale in (False, True):
        with pytest.raises(chunk_spill.SpillError, match="contains|inside"):
            chunk_spill.preflight(args, plan, remove_stale=remove_stale)
    assert _snapshot(tmp_path) == before


def test_a_spill_dir_inside_the_segment_folder_is_allowed(tmp_path):
    plan = _dense_plan((32, 64, 64))
    args = SimpleNamespace(output_zarr=tmp_path / "seg" / "ink.zarr", accumulator_max_gb=0.001,
                           accumulator_spill_dir=None, tifxyz_dir=tmp_path / "seg")
    assert chunk_spill.preflight(args, plan).spill_dir == tmp_path / "seg" / "ink.zarr.accum-spill"


def test_a_filesystem_root_is_refused_without_touching_anything(tmp_path, monkeypatch):
    plan = _dense_plan((32, 64, 64))
    root = Path(tmp_path.anchor)

    def forbidden(*args, **kwargs):
        raise AssertionError("nothing may be deleted")

    monkeypatch.setattr(chunk_spill.os, "unlink", forbidden)
    monkeypatch.setattr(chunk_spill.os, "rmdir", forbidden)
    monkeypatch.setattr(Path, "unlink", forbidden)
    monkeypatch.setattr(Path, "rmdir", forbidden)
    for remove_stale in (False, True):
        with pytest.raises(chunk_spill.SpillError, match="filesystem root"):
            chunk_spill.preflight(_args(tmp_path, root), plan, remove_stale=remove_stale)
    with pytest.raises(chunk_spill.SpillError):
        chunk_spill.remove_stale_spill_dir(root)


def _make_link(link, target, kind):
    import subprocess
    import sys

    if kind == "symlink":
        try:
            os.symlink(target, link, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"cannot create a directory symlink here: {exc}")
    else:
        if sys.platform != "win32":
            pytest.skip("junctions are Windows-only")
        result = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, text=True)
        if result.returncode != 0:
            pytest.skip(f"cannot create a junction here: {result.stdout}{result.stderr}")


@pytest.mark.parametrize("kind", ["symlink", "junction"])
def test_links_and_junctions_are_never_followed(tmp_path, kind):
    plan = _dense_plan((32, 64, 64))
    target = _abandoned_spill_dir(tmp_path / "real_spill", plan)
    link = tmp_path / "linked_spill"
    _make_link(link, target, kind)
    before = _snapshot(target)
    with pytest.raises(chunk_spill.SpillError, match="link|junction|reparse"):
        chunk_spill.preflight(_args(tmp_path, link), plan, remove_stale=True)
    assert _snapshot(target) == before and os.path.lexists(link)


def test_a_missing_drive_or_share_fails_promptly(tmp_path):
    import string
    import subprocess
    import sys

    if sys.platform != "win32":
        pytest.skip("drive letters are Windows-only")
    free = next((c for c in reversed(string.ascii_uppercase) if not Path(f"{c}:/").exists()), None)
    if free is None:
        pytest.skip("no unused drive letter")
    code = (
        "from pathlib import Path\nfrom types import SimpleNamespace\n"
        "from vesuvius.ink_detection.inference import chunk_spill as c\n"
        f"try:\n    c._existing_parent(Path('{free}:/spill/x'))\nexcept c.SpillError as e:\n    print('REFUSED', e)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60,
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    assert "REFUSED" in result.stdout and "not available" in result.stdout, result.stderr[-2000:]


@pytest.mark.parametrize("cap, match", [
    (1e-12, "positive finite|minimum"),
    (CHUNK_BYTES / 2**30, "minimum"),
    (1.5 * CHUNK_BYTES / 2**30, "minimum"),
    (1e300, "finite"),
    (float("inf"), "finite"),
])
def test_unusable_caps_are_refused_before_any_output(tmp_path, monkeypatch, cap, match):
    plan = _dense_plan((32, 64, 64))
    with pytest.raises(chunk_spill.SpillError, match=match):
        _command(tmp_path, monkeypatch, plan, "out.zarr", cap=cap)
    assert not (tmp_path / "out.zarr").exists() and not (tmp_path / "out.zarr.accum-spill").exists()


def test_the_minimum_cap_is_two_of_the_largest_chunks(tmp_path):
    plan = _dense_plan((32, 64, 64))
    args = _args(tmp_path, None)
    args.accumulator_max_gb = 2 * CHUNK_BYTES / 2**30
    assert chunk_spill.preflight(args, plan).max_bytes == 2 * CHUNK_BYTES
    clamped = _dense_plan((24, 40, 40), chunk=16)  # edge chunks are smaller; the largest decides
    args.accumulator_max_gb = 2 * CHUNK_BYTES / 2**30
    assert chunk_spill.preflight(args, clamped).max_bytes == 2 * CHUNK_BYTES


_HOLDER = r"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[1])
import test_native_chunk_spill as t
from vesuvius.ink_detection.inference import chunk_spill
plan = t._dense_plan((32, 64, 64))
acc = chunk_spill.SpillingChunkAccumulator3D(
    output=np.zeros(plan.array_shape_zyx, np.uint8), target_chunks=set(plan.target_chunks),
    contribution_counts=plan.contribution_counts, chunk_shape_zyx=plan.chunk_shape_zyx,
    max_bytes=t.CHUNK_BYTES, spill_dir=Path(sys.argv[2]))
weights = np.ones(plan.patch_size_zyx, np.float32)
for patch in plan.patches[:6]:
    acc.add_patch(patch_start_zyx=(patch.z0, patch.y0, patch.x0),
                  probabilities=np.full(plan.patch_size_zyx, 0.5, np.float32), weights=weights)
print("READY", flush=True)
if sys.argv[3] == "die":
    import os
    os._exit(9)  # a hard kill: no cleanup runs
sys.stdin.read()
acc.close()
"""


def _holder(tmp_path, spill, mode):
    import subprocess
    import sys

    script = tmp_path / "holder.py"
    script.write_text(_HOLDER, encoding="utf-8")
    child = subprocess.Popen(
        [sys.executable, str(script), str(Path(__file__).parent), str(spill), mode],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert child.stdout.readline().strip() == "READY", child.stderr.read()[-2000:]
    return child


def test_another_process_live_spill_dir_is_refused_then_cleaned_by_its_owner(tmp_path):
    plan = _dense_plan((32, 64, 64))
    spill = tmp_path / "spill"
    child = _holder(tmp_path, spill, "hold")
    try:
        before = _snapshot(spill)
        with pytest.raises(chunk_spill.SpillError, match="in use"):
            chunk_spill.preflight(_args(tmp_path, spill), plan, remove_stale=True)
        assert _snapshot(spill) == before
    finally:
        child.communicate("", timeout=120)
    assert child.returncode == 0 and not spill.exists()


def test_a_hard_killed_runs_spill_dir_is_stale_and_removed_with_overwrite(tmp_path):
    plan = _dense_plan((32, 64, 64))
    spill = tmp_path / "spill"
    child = _holder(tmp_path, spill, "die")
    child.communicate(timeout=120)
    assert child.returncode == 9 and any(spill.glob("*.f32"))
    with pytest.raises(chunk_spill.SpillError, match="already exists"):
        chunk_spill.preflight(_args(tmp_path, spill), plan)
    chunk_spill.preflight(_args(tmp_path, spill), plan, remove_stale=True)
    assert not spill.exists()


@pytest.mark.parametrize("value", [1e-12, 0.0, -1.0, float("nan"), float("inf"), 1e300])
def test_cap_bytes_refuses_unrepresentable_values_even_for_empty_plans(value):
    with pytest.raises(chunk_spill.SpillError, match="positive finite"):
        chunk_spill.cap_bytes(SimpleNamespace(accumulator_max_gb=value))
    empty = dataclasses.replace(_dense_plan((32, 64, 64)), target_chunks=frozenset(), patches=(),
                                contribution_counts={})
    with pytest.raises(chunk_spill.SpillError, match="positive finite"):
        chunk_spill.validated_cap_bytes(SimpleNamespace(accumulator_max_gb=value), empty)
