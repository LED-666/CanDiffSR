"""Restore fixed-size tiles and feather their overlaps in output coordinates."""

from collections.abc import Callable

import torch

TILE_SIZE = 512
DEFAULT_TILE_OVERLAP = 64


def _reflect_pad(tile: torch.Tensor, size: int) -> torch.Tensor:
    for axis in (-2, -1):
        length = tile.size(axis)
        if length == size:
            continue
        positions = torch.arange(size, device=tile.device)
        if length == 1:
            indices = torch.zeros_like(positions)
        else:
            offset = positions.remainder(2 * (length - 1))
            indices = torch.minimum(offset, 2 * (length - 1) - offset)
        tile = tile.index_select(axis, indices)
    return tile


def _starts(length: int, size: int, overlap: int) -> range:
    stride = size - overlap
    return range(0, max(0, length - size) + stride, stride)


def _feather(length: int, fade_in: bool, fade_out: bool, ramp: torch.Tensor) -> torch.Tensor:
    weights = ramp.new_ones(length)
    if ramp.numel():
        if fade_in:
            weights[:len(ramp)] *= ramp
        if fade_out:
            weights[-len(ramp):] *= ramp.flip(0)
    return weights


@torch.inference_mode()
def restore_tiled(
    image: torch.Tensor,
    restore_tile: Callable[[torch.Tensor], torch.Tensor],
    *,
    input_mode: str = "upsampled",
    tile_overlap: int = DEFAULT_TILE_OVERLAP,
) -> torch.Tensor:
    """Restore BCHW tiles with a callback that returns floating-point 512² output.

    Native inputs use 128² tiles, which the callback pre-upsamples for the model.
    Tile overlap is always in SR pixels. The output stays on the callback's device.
    """
    if input_mode not in {"native", "upsampled"}:
        raise ValueError(f"Unknown tiled input mode: {input_mode}")
    if not 0 <= tile_overlap < TILE_SIZE or tile_overlap % 4:
        raise ValueError("Tile overlap must be a multiple of 4 in [0, 512).")
    if image.ndim != 4 or not all(image.shape):
        raise ValueError("Tiled inference expects a non-empty BCHW tensor.")

    scale = 4 if input_mode == "native" else 1
    size = TILE_SIZE // scale
    height, width = image.shape[-2:]
    rows = _starts(height, size, tile_overlap // scale)
    columns = _starts(width, size, tile_overlap // scale)
    blend = None
    for top in rows:
        for left in columns:
            source = image[..., top:top + size, left:left + size]
            predicted = restore_tile(_reflect_pad(source, size))
            if (
                predicted.ndim != 4
                or predicted.size(0) != image.size(0)
                or predicted.shape[-2:] != (TILE_SIZE, TILE_SIZE)
                or not predicted.is_floating_point()
            ):
                raise ValueError("Tile restorer must return a floating-point BCHW tensor with 512x512 output.")

            valid_h, valid_w = (length * scale for length in source.shape[-2:])
            prediction = predicted[..., :valid_h, :valid_w]
            if len(rows) == len(columns) == 1:
                return prediction

            if blend is None:
                dtype = torch.float64 if predicted.dtype == torch.float64 else torch.float32
                output_shape = (height * scale, width * scale)
                canvas = predicted.new_zeros((*predicted.shape[:2], *output_shape), dtype=dtype)
                total = predicted.new_zeros(output_shape, dtype=dtype)
                ramp = torch.arange(1, tile_overlap + 1, device=predicted.device, dtype=dtype) / (tile_overlap + 1)
                blend = canvas, total, ramp

            canvas, total, ramp = blend
            vertical = _feather(valid_h, top != 0, top != rows[-1], ramp)
            horizontal = _feather(valid_w, left != 0, left != columns[-1], ramp)
            weight = vertical[:, None] * horizontal[None, :]
            y, x = top * scale, left * scale
            region = canvas[..., y:y + valid_h, x:x + valid_w]
            accumulated = total[y:y + valid_h, x:x + valid_w]
            previous_weight = accumulated / (accumulated + weight)
            # This weighted mean also preserves identical predictions exactly.
            region.copy_(torch.lerp(prediction.to(canvas.dtype), region, previous_weight))
            accumulated.add_(weight)

    assert blend is not None
    return blend[0]
