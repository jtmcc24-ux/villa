"""Segmentation-free (box, z-range, whole-volume) native 3D inference tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vc_reader.reader import open_group

from vesuvius.ink_detection.config import NormalizationConfig
from vesuvius.ink_detection.inference import infer_full3d_tifxyz as native
from vesuvius.ink_detection.inference import infer_full3d_volume as region


class ChunkedArray:
    """In-memory ZYX array with the shape/chunks/slicing a reader exposes."""

    def __init__(self, data: np.ndarray, chunks):
        self.data = data
        self.shape = data.shape
        self.chunks = tuple(chunks)
        self.dtype = data.dtype

    def __getitem__(self, key):
        return self.data[key]


def _box(**kwargs):
    return region.region_box_zyx((10, 12, 14), **kwargs)


def test_region_box_whole_z_range_bbox_and_clipping():
    assert _box() == ((0, 0, 0), (10, 12, 14))
    assert _box(z_range=(3, 7)) == ((3, 0, 0), (7, 12, 14))
    assert _box(bbox_zyx=(1, 2, 3, 4, 5, 6)) == ((1, 2, 3), (4, 5, 6))
    # Stops past the edge are clipped; the last voxel is reachable.
    assert _box(z_range=(9, 100)) == ((9, 0, 0), (10, 12, 14))
    assert _box(bbox_zyx=(0, 0, 0, 99, 99, 99)) == ((0, 0, 0), (10, 12, 14))


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"z_range": (5, 5)}, "below its stop"),
        ({"z_range": (6, 2)}, "below its stop"),
        ({"z_range": (-1, 4)}, "negative"),
        ({"z_range": (10, 12)}, "outside the array"),
        ({"bbox_zyx": (0, 0, 14, 1, 1, 20)}, "outside the array"),
        ({"bbox_zyx": (0, 0, 0, 1, 1)}, "six integers"),
        ({"z_range": (1, 2, 3)}, "two integers"),
        ({"z_range": (0, 1), "bbox_zyx": (0, 0, 0, 1, 1, 1)}, "at most one"),
    ],
)
def test_region_box_rejects_invalid_regions(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _box(**kwargs)


def test_region_box_rejects_invalid_array_shapes():
    with pytest.raises(ValueError):
        region.region_box_zyx((0, 4, 4))
    with pytest.raises(ValueError):
        region.region_box_zyx((4, 4))


def test_region_chunks_on_and_off_chunk_boundaries_and_partial_edge_chunks():
    kwargs = {"array_shape_zyx": (10, 8, 8), "chunk_shape_zyx": (4, 4, 4)}
    chunks = region.region_chunks((0, 0, 0), (4, 4, 4), **kwargs)
    assert chunks == {native.ChunkId(0, 0, 0)}
    chunks = region.region_chunks((3, 0, 0), (5, 4, 4), **kwargs)
    assert chunks == {native.ChunkId(0, 0, 0), native.ChunkId(1, 0, 0)}
    # z = 8..10 is the partial last chunk of a 10-voxel axis.
    chunks = region.region_chunks((9, 0, 0), (10, 8, 8), **kwargs)
    assert {chunk.z for chunk in chunks} == {2} and len(chunks) == 4
    whole = region.region_chunks((0, 0, 0), (10, 8, 8), **kwargs)
    assert len(whole) == 3 * 2 * 2


def _region_plan(**overrides):
    values = {
        "volume_path": "memory://volume",
        "array_shape_zyx": (8, 8, 8),
        "chunk_shape_zyx": (4, 4, 4),
        "patch_size_zyx": (4, 4, 4),
        "overlap": 0.5,
        "starts_zyx": (0, 0, 0),
        "stops_zyx": (8, 8, 8),
    }
    values.update(overrides)
    return region.build_region_plan(**values)


def test_region_plan_matches_the_tifxyz_plan_for_the_same_target_chunks():
    tifxyz_plan = native.build_native_plan(
        volume_path="memory://volume",
        array_shape_zyx=(12, 12, 12),
        chunk_shape_zyx=(4, 4, 4),
        x=np.array([1.0, 6.5]),
        y=np.array([1.0, 6.5]),
        z=np.array([1.0, 6.5]),
        valid=np.array([True, True]),
        patch_size_zyx=(6, 6, 6),
        overlap=0.5,
        chunk_halo=1,
        write_region="expanded",
        max_target_chunks=None,
    )
    plan = region.build_region_plan(
        volume_path="memory://volume",
        array_shape_zyx=(12, 12, 12),
        chunk_shape_zyx=(4, 4, 4),
        patch_size_zyx=(6, 6, 6),
        overlap=0.5,
        starts_zyx=(0, 0, 0),
        stops_zyx=(12, 12, 12),
    )
    # The surface's expanded chunks cover this whole volume, so both plans target every chunk.
    assert len(tifxyz_plan.target_chunks) == 27
    assert plan.target_chunks == tifxyz_plan.target_chunks
    assert plan.patches == tifxyz_plan.patches
    assert plan.contribution_counts == tifxyz_plan.contribution_counts
    assert plan.stride_zyx == tifxyz_plan.stride_zyx


@pytest.mark.parametrize("overlap, stride", [(0.5, 2), (0.25, 3), (0.0, 4)])
def test_whole_volume_plan_covers_every_voxel_on_the_global_grid(overlap, stride):
    shape = (10, 9, 8)
    plan = _region_plan(array_shape_zyx=shape, overlap=overlap, stops_zyx=shape)
    assert plan.stride_zyx == (stride,) * 3
    assert len(plan.target_chunks) == 3 * 3 * 2
    coverage = np.zeros(shape, dtype=np.int32)
    for patch in plan.patches:
        starts = (patch.z0, patch.y0, patch.x0)
        assert all(0 <= starts[axis] <= shape[axis] - 4 for axis in range(3))
        coverage[
            patch.z0 : patch.z0 + 4, patch.y0 : patch.y0 + 4, patch.x0 : patch.x0 + 4
        ] += 1
    assert coverage.min() >= 1
    if overlap == 0.0:
        # On a divisible shape, overlap 0 tiles exactly: every voxel once.
        # (On the shape above the last start is clamped to the edge, as upstream.)
        tiled = _region_plan(overlap=0.0)
        assert len(tiled.patches) == 8
        assert all(count == 1 for count in tiled.contribution_counts.values())


def test_z_range_plan_writes_only_the_chunks_it_touches():
    plan = _region_plan(starts_zyx=(5, 0, 0), stops_zyx=(6, 8, 8))
    assert {chunk.z for chunk in plan.target_chunks} == {1}
    assert len(plan.target_chunks) == 4
    assert all(patch.z0 + 4 > 4 for patch in plan.patches)


def test_region_plan_truncates_to_the_first_target_chunks():
    plan = _region_plan(max_target_chunks=2)
    assert len(plan.occupied_chunks) == 8
    assert plan.target_chunks == set(sorted(plan.occupied_chunks)[:2])


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"overlap": 1.0}, "overlap"),
        ({"overlap": -0.1}, "overlap"),
        ({"max_target_chunks": 0}, "max_target_chunks"),
        ({"patch_size_zyx": (9, 4, 4)}, "larger than the array"),
        ({"chunk_shape_zyx": (0, 4, 4)}, "positive"),
    ],
)
def test_region_plan_rejects_invalid_parameters(overrides, error):
    with pytest.raises(ValueError, match=error):
        _region_plan(**overrides)


def test_parse_args_forwards_execution_options_and_rejects_segment_options(tmp_path):
    args = region.parse_args(
        ["vol.zarr", "model.pth", "out.zarr", "--z-range", "3", "9", "--overlap", "0.25",
         "--batch-size", "2", "--num-workers", "0"]
    )
    assert args.tifxyz_dir is None
    assert args.volume == "vol.zarr" and args.z_range == [3, 9] and args.bbox is None
    assert args.overlap == 0.25 and args.batch_size == 2 and args.num_workers == 0
    whole = region.parse_args(["vol.zarr", "model.pth", "out.zarr"])
    assert whole.bbox is None and whole.z_range is None
    for bad in (
        ["--chunk-halo", "2"],
        ["--write-region=occupied"],
        # Abbreviations the tifxyz parser would otherwise accept and this command ignore.
        ["--chunk-h", "2"],
        ["--chunk_h=2"],
        ["--chunk-h", "1"],
        ["--write-reg", "occupied"],
        ["--write_r=occupied"],
        ["--bbox", "0", "0", "0", "1", "1", "1", "--z-range", "0", "1"],
        ["--batch-size", "0"],
        ["--skip-chunks-below", "1"],
    ):
        with pytest.raises(SystemExit):
            region.parse_args(["vol.zarr", "model.pth", "out.zarr", *bad])


def _config(mode="full_3d", crop=(4, 4, 4)):
    return SimpleNamespace(
        data=SimpleNamespace(mode=mode, normalization=NormalizationConfig.from_value("none")),
        model=SimpleNamespace(crop_size=crop),
    )


@pytest.mark.parametrize("mode", ["flat", "full_3d_single_wrap"])
def test_checkpoints_that_need_a_segment_or_are_flat_are_refused(monkeypatch, mode):
    monkeypatch.setattr(native, "_load_checkpoint_config", lambda path: (object(), _config(mode)))
    monkeypatch.setattr(
        native, "_open_shared_volume", lambda *a, **k: pytest.fail("volume must stay closed")
    )
    args = region.parse_args(["vol.zarr", "model.pth", "out.zarr", "--plan-only"])
    with pytest.raises(ValueError, match="full_3d"):
        region.run_command(args)


def test_unsuitable_checkpoints_are_refused_before_model_or_output(tmp_path, monkeypatch):
    monkeypatch.setattr(
        native, "_load_checkpoint_config", lambda path: (object(), _config("full_3d_single_wrap"))
    )
    monkeypatch.setattr(native, "_load_native_model", lambda *a: pytest.fail("no model"))
    output = tmp_path / "never.zarr"
    args = region.parse_args(["vol.zarr", "model.pth", str(output)])
    with pytest.raises(ValueError, match="full_3d"):
        region.run_command(args)
    assert not output.exists()


def test_dataset_without_a_segment_reads_ct_only_and_single_wrap_needs_one(monkeypatch):
    volume = ChunkedArray(np.full((4, 4, 4), 7, dtype=np.uint8), (4, 4, 4))
    monkeypatch.setattr(native, "_open_shared_volume", lambda *a, **k: volume)
    dataset = native.NativePatchDataset(
        tifxyz_dir=None,
        volume_path="memory://volume",
        resolution="0",
        patches=(native.PatchSpec(0, 0, 0),),
        patch_size_zyx=(4, 4, 4),
        config=_config(),
    )
    image, start = dataset[0]
    assert image.shape == (1, 4, 4, 4) and torch.all(image == 7)
    assert start.tolist() == [0, 0, 0]
    with pytest.raises(ValueError, match="needs a tifxyz"):
        native.NativePatchDataset(
            tifxyz_dir=None,
            volume_path="memory://volume",
            resolution="0",
            patches=(),
            patch_size_zyx=(4, 4, 4),
            config=_config("full_3d_single_wrap"),
        )


class HalfModel(torch.nn.Module):
    def forward(self, images):
        return torch.zeros((images.shape[0], 1, *images.shape[-3:]), dtype=images.dtype)


def _run(tmp_path, monkeypatch, data, extra):
    volume = ChunkedArray(data, (4, 4, 4))
    monkeypatch.setattr(native, "_load_checkpoint_config", lambda path: (object(), _config()))
    monkeypatch.setattr(native, "_open_shared_volume", lambda *a, **k: volume)
    monkeypatch.setattr(
        native,
        "_load_native_model",
        lambda *a: native.NativeModelBundle(
            model=HalfModel(), device=torch.device("cpu"), amp_dtype=None
        ),
    )
    output = tmp_path / "out.zarr"
    args = region.parse_args(
        ["vol.zarr", "model.pth", str(output), "--num-workers", "0", "--blend-mode",
         "constant", *extra]
    )
    assert region.run_command(args) == 0
    return np.asarray(open_group(output)["0"]), open_group(output)


def test_whole_volume_command_writes_every_chunk_and_all_levels(tmp_path, monkeypatch):
    level0, group = _run(tmp_path, monkeypatch, np.ones((8, 8, 8), np.uint8), [])
    assert np.all(level0 == 128)  # sigmoid(0) = 0.5 -> 128
    assert sorted(group.array_keys()) == [str(level) for level in range(6)]


def test_z_range_command_leaves_other_chunks_unwritten(tmp_path, monkeypatch):
    level0, _ = _run(tmp_path, monkeypatch, np.ones((8, 8, 8), np.uint8), ["--z-range", "5", "6"])
    assert np.all(level0[4:] == 128) and not level0[:4].any()


def test_plan_only_reads_no_model_and_writes_nothing(tmp_path, monkeypatch):
    volume = ChunkedArray(np.ones((8, 8, 8), np.uint8), (4, 4, 4))
    monkeypatch.setattr(native, "_load_checkpoint_config", lambda path: (object(), _config()))
    monkeypatch.setattr(native, "_open_shared_volume", lambda *a, **k: volume)
    monkeypatch.setattr(native, "_load_native_model", lambda *a: pytest.fail("no model"))
    output = tmp_path / "never.zarr"
    args = region.parse_args(["vol.zarr", "model.pth", str(output), "--plan-only"])
    assert region.run_command(args) == 0
    assert not output.exists()
