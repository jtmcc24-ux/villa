"""Segmentation-free native 3D ink inference over a box, z-range or whole volume.

``infer_full3d_tifxyz`` plans its work from a segment: it predicts the chunks a
tifxyz surface passes through. This command plans from a region of the volume
instead, so a ``full_3d`` checkpoint (one CT input channel) runs without any
segment, mesh or surface. Everything after planning is shared with the tifxyz
command: the same global patch grid, the same Gaussian-weighted chunk
accumulator, the same six-level uint8 OME-Zarr and the same execution options.
For the chunks both commands write, the same patches therefore contribute in
the same order.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Callable, Sequence

import torch

from vesuvius.ink_detection.inference import infer_full3d_tifxyz as native


LOGGER = logging.getLogger("vesuvius.ink_detection.inference.infer_full3d_volume")
SUPPORTED_MODES = frozenset({"full_3d"})
# Options of the tifxyz command that only make sense with a segment.
SEGMENT_ONLY_OPTIONS = ("--chunk-halo", "--chunk_halo", "--write-region", "--write_region")


def region_box_zyx(
    array_shape_zyx: Sequence[int],
    *,
    bbox_zyx: Sequence[int] | None = None,
    z_range: Sequence[int] | None = None,
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Return the half-open ZYX box to predict, clipped to the array.

    ``bbox_zyx`` is ``(z0, y0, x0, z1, y1, x1)`` and ``z_range`` is ``(z0, z1)``;
    with neither, the whole array is used. Starts must lie inside the array and
    be below their stops; stops past the array edge are clipped to it.
    """

    shape = native._validate_zyx_shape("array_shape_zyx", array_shape_zyx)
    if bbox_zyx is not None and z_range is not None:
        raise ValueError("Give at most one of a bounding box and a z-range")
    if bbox_zyx is not None:
        values = [int(value) for value in bbox_zyx]
        if len(values) != 6:
            raise ValueError(f"A bounding box needs six integers z0 y0 x0 z1 y1 x1, got {values}")
        starts, stops = values[:3], values[3:]
    elif z_range is not None:
        values = [int(value) for value in z_range]
        if len(values) != 2:
            raise ValueError(f"A z-range needs two integers z0 z1, got {values}")
        starts, stops = [values[0], 0, 0], [values[1], shape[1], shape[2]]
    else:
        starts, stops = [0, 0, 0], list(shape)
    for axis, name in enumerate("zyx"):
        if starts[axis] < 0:
            raise ValueError(f"Region {name} start {starts[axis]} is negative")
        if starts[axis] >= stops[axis]:
            raise ValueError(
                f"Region {name} start {starts[axis]} must be below its stop {stops[axis]}"
            )
        if starts[axis] >= shape[axis]:
            raise ValueError(
                f"Region {name} start {starts[axis]} lies outside the array (size {shape[axis]})"
            )
    clipped_stops = tuple(min(int(stops[axis]), shape[axis]) for axis in range(3))
    return tuple(int(value) for value in starts), clipped_stops


def region_chunks(
    starts_zyx: Sequence[int],
    stops_zyx: Sequence[int],
    *,
    array_shape_zyx: Sequence[int],
    chunk_shape_zyx: Sequence[int],
) -> set[native.ChunkId]:
    """Return every storage chunk that intersects a half-open ZYX box."""

    return set(
        native.chunks_overlapping_box(
            tuple(int(value) for value in starts_zyx),
            tuple(int(value) for value in stops_zyx),
            chunk_shape_zyx=native._validate_zyx_shape("chunk_shape_zyx", chunk_shape_zyx),
            array_shape_zyx=native._validate_zyx_shape("array_shape_zyx", array_shape_zyx),
        )
    )


def build_region_plan(
    *,
    volume_path: str,
    array_shape_zyx: Sequence[int],
    chunk_shape_zyx: Sequence[int],
    patch_size_zyx: Sequence[int],
    overlap: float,
    starts_zyx: Sequence[int],
    stops_zyx: Sequence[int],
    keep_chunks: Callable[[set[native.ChunkId]], set[native.ChunkId]] | None = None,
    max_target_chunks: int | None = None,
) -> native.NativePlan:
    """Plan every chunk intersecting a box on the tifxyz command's patch grid.

    ``keep_chunks`` optionally filters the region's chunks (a caller's own
    selection). Output is written for whole chunks, so the written box is the
    region rounded out to chunk boundaries.
    """

    array_shape_zyx = native._validate_zyx_shape("array_shape_zyx", array_shape_zyx)
    chunk_shape_zyx = native._validate_zyx_shape("chunk_shape_zyx", chunk_shape_zyx)
    patch_size_zyx = native._validate_zyx_shape("patch_size_zyx", patch_size_zyx)
    if not 0.0 <= float(overlap) < 1.0:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    if max_target_chunks is not None and int(max_target_chunks) <= 0:
        raise ValueError(f"max_target_chunks must be positive, got {max_target_chunks}")
    if any(patch_size_zyx[axis] > array_shape_zyx[axis] for axis in range(3)):
        raise ValueError(
            f"Patch size {patch_size_zyx} is larger than the array {array_shape_zyx}"
        )
    region = region_chunks(
        starts_zyx,
        stops_zyx,
        array_shape_zyx=array_shape_zyx,
        chunk_shape_zyx=chunk_shape_zyx,
    )
    if not region:
        raise ValueError(f"Region {tuple(starts_zyx)}-{tuple(stops_zyx)} covers no chunk")
    target = set(region if keep_chunks is None else keep_chunks(set(region)))
    if not target <= region:
        raise ValueError("keep_chunks returned chunks outside the region")
    if max_target_chunks is not None and len(target) > int(max_target_chunks):
        target = set(sorted(target)[: int(max_target_chunks)])
    # The region plays the role of the segment's occupied and expanded chunks.
    return native.plan_target_chunks(
        volume_path=volume_path,
        array_shape_zyx=array_shape_zyx,
        chunk_shape_zyx=chunk_shape_zyx,
        occupied_chunks=region,
        expanded_chunks=region,
        target_chunks=target,
        patch_size_zyx=patch_size_zyx,
        overlap=overlap,
    )


def parse_args(argv: Sequence[str] | None = None):
    """Parse region options, then the tifxyz command's execution options."""

    parser = argparse.ArgumentParser(
        prog="python -m vesuvius.ink_detection.inference.infer_full3d_volume",
        description=(
            "Run native full-3D ink inference over a box, z-range or whole volume, "
            "without a segment, and write a six-level uint8 OME-Zarr. Execution "
            "options (--batch-size, --overlap, --amp-dtype, --tta, --device, ...) are "
            "those of infer_full3d_tifxyz."
        ),
        allow_abbrev=False,
    )
    parser.add_argument("volume", help="OME-Zarr volume: local path, s3:// or https://")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_zarr", type=Path)
    region = parser.add_mutually_exclusive_group()
    region.add_argument(
        "--bbox",
        nargs=6,
        type=int,
        metavar=("Z0", "Y0", "X0", "Z1", "Y1", "X1"),
        help="Half-open box in voxels of the --resolution level.",
    )
    region.add_argument(
        "--z-range",
        nargs=2,
        type=int,
        metavar=("Z0", "Z1"),
        help="Half-open z-range over the full YX extent.",
    )
    own, rest = parser.parse_known_args(argv)
    for option in SEGMENT_ONLY_OPTIONS:
        if any(item == option or item.startswith(option + "=") for item in rest):
            parser.error(f"{option} applies only to segment-planned inference")
    args = native.parse_args([str(own.volume), str(own.checkpoint), str(own.output_zarr), *rest])
    args.tifxyz_dir = None
    for name, value in vars(own).items():
        setattr(args, name, value)
    return args


def _volume_source(volume: str) -> str:
    if native.is_url_like(volume):
        return str(volume)
    return str(Path(volume).expanduser().resolve())


def _plan_from_args(args):
    payload, config = native._load_checkpoint_config(args.checkpoint)
    mode = config.data.mode
    if mode not in SUPPORTED_MODES:
        raise ValueError(
            "infer_full3d_volume needs a checkpoint with mode 'full_3d' (one CT "
            f"channel); got {mode!r}. 'full_3d_single_wrap' models need a segment: "
            "use infer_full3d_tifxyz."
        )
    if int(args.resolution) < 0:
        raise ValueError(f"--resolution must be non-negative, got {args.resolution}")
    volume_path = _volume_source(args.volume)
    volume = native._open_shared_volume(
        volume_path, args.resolution, cache_dir=args.cache_dir, cache_max_gb=args.cache_max_gb
    )
    shape = tuple(int(value) for value in volume.shape)
    chunks = tuple(int(value) for value in (volume.chunks or volume.shape))
    if len(shape) != 3 or len(chunks) != 3:
        raise ValueError(f"Expected a 3D ZYX input array, got shape={shape}, chunks={chunks}")
    starts, stops = region_box_zyx(shape, bbox_zyx=args.bbox, z_range=args.z_range)
    plan = build_region_plan(
        volume_path=volume_path,
        array_shape_zyx=shape,
        chunk_shape_zyx=chunks,
        patch_size_zyx=config.model.crop_size,
        overlap=args.overlap,
        starts_zyx=starts,
        stops_zyx=stops,
        max_target_chunks=args.max_target_chunks,
    )
    return plan, payload, config


def summarize_plan(plan: native.NativePlan) -> None:
    """Log the region, the chunks written and the patch count."""

    LOGGER.info("Input volume: %s", plan.volume_path)
    LOGGER.info("Input shape=%s chunks=%s", plan.array_shape_zyx, plan.chunk_shape_zyx)
    LOGGER.info(
        "Patch size=%s stride=%s region_chunks=%d target_chunks=%d inference_patches=%d",
        plan.patch_size_zyx,
        plan.stride_zyx,
        len(plan.occupied_chunks),
        len(plan.target_chunks),
        len(plan.patches),
    )


def run_command(args) -> int:
    """Plan a region, then run the shared native model and output lifecycle."""

    plan, payload, config = _plan_from_args(args)
    summarize_plan(plan)
    if args.plan_only:
        return 0
    bundle = native._load_native_model(payload, config, args)
    arrays = native.create_output_zarr(
        args.output_zarr,
        shape_zyx=plan.array_shape_zyx,
        chunks_zyx=plan.chunk_shape_zyx,
        overwrite=args.overwrite,
    )
    if config.data.mode not in SUPPORTED_MODES:
        raise ValueError(f"Segmentation-free inference needs mode 'full_3d', got {config.data.mode!r}")
    dataset = native.NativePatchDataset(
        tifxyz_dir=None,
        volume_path=plan.volume_path,
        resolution=args.resolution,
        patches=plan.patches,
        patch_size_zyx=plan.patch_size_zyx,
        config=config,
        cache_dir=args.cache_dir,
        cache_max_gb=args.cache_max_gb,
    )
    native.run_native_inference(
        args=args,
        bundle=bundle,
        dataset=dataset,
        plan=plan,
        output=arrays[0],
        importance_map=native.create_importance_map(plan.patch_size_zyx, mode=args.blend_mode),
    )
    native.build_downsample_levels(
        arrays,
        level0_written_chunks=set(plan.target_chunks),
        workers=args.downsample_workers,
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run segmentation-free native full-3D inference."""

    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper()),
        format="[%(asctime)s] %(levelname)s %(message)s",
    )
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")
    return run_command(args)


if __name__ == "__main__":
    raise SystemExit(main())
