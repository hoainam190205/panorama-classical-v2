from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import PanoramaConfig
from .models import PreparedImage


@dataclass(slots=True)
class WarpedLayer:
    image: np.ndarray
    mask: np.ndarray
    corner: tuple[int, int]
    index: int


def _corners(shape: tuple[int, int], H: np.ndarray) -> np.ndarray:
    h, w = shape[:2]
    pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def warp_layers(
    prepared: list[PreparedImage],
    indices: list[int],
    transforms: dict[int, np.ndarray],
    cfg: PanoramaConfig,
) -> tuple[list[WarpedLayer], np.ndarray, tuple[int, int]]:
    all_corners = [_corners(prepared[idx].image.shape[:2], transforms[idx]) for idx in indices]
    stacked = np.vstack(all_corners)
    x_min, y_min = np.floor(stacked.min(axis=0)).astype(int)
    x_max, y_max = np.ceil(stacked.max(axis=0)).astype(int)
    width, height = int(x_max - x_min), int(y_max - y_min)
    if width <= 0 or height <= 0:
        raise RuntimeError("Canvas panorama không hợp lệ")
    mp = width * height / 1e6
    if mp > cfg.max_canvas_megapixels:
        raise RuntimeError(
            f"Canvas {width}×{height} ({mp:.1f} MP) vượt giới hạn "
            f"{cfg.max_canvas_megapixels:.1f} MP"
        )

    shift = np.asarray(
        [[1.0, 0.0, -x_min], [0.0, 1.0, -y_min], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    layers: list[WarpedLayer] = []
    union_mask = np.zeros((height, width), dtype=np.uint8)

    for idx in indices:
        H_canvas = shift @ transforms[idx]
        wc = _corners(prepared[idx].image.shape[:2], H_canvas)
        lx1, ly1 = np.floor(wc.min(axis=0)).astype(int)
        lx2, ly2 = np.ceil(wc.max(axis=0)).astype(int)
        local_w = max(1, int(lx2 - lx1))
        local_h = max(1, int(ly2 - ly1))
        local_shift = np.asarray(
            [[1.0, 0.0, -lx1], [0.0, 1.0, -ly1], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        H_local = local_shift @ H_canvas
        warped = cv2.warpPerspective(
            prepared[idx].image,
            H_local,
            (local_w, local_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        mask = cv2.warpPerspective(
            prepared[idx].valid_mask,
            H_local,
            (local_w, local_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
        )
        mask = np.where(mask > 0, 255, 0).astype(np.uint8)
        layers.append(WarpedLayer(warped, mask, (int(lx1), int(ly1)), idx))

        y1, x1 = int(ly1), int(lx1)
        y2 = min(height, y1 + local_h)
        x2 = min(width, x1 + local_w)
        if y2 > y1 and x2 > x1:
            union_mask[y1:y2, x1:x2] = np.maximum(
                union_mask[y1:y2, x1:x2],
                mask[: y2 - y1, : x2 - x1],
            )
    return layers, union_mask, (width, height)


def apply_exposure_compensation(
    layers: list[WarpedLayer],
    cfg: PanoramaConfig,
) -> list[WarpedLayer]:
    if cfg.exposure_compensation == "none":
        return layers
    mode_map = {
        "gain": cv2.detail.ExposureCompensator_GAIN,
        "gain_blocks": cv2.detail.ExposureCompensator_GAIN_BLOCKS,
    }
    compensator = cv2.detail.ExposureCompensator_createDefault(mode_map[cfg.exposure_compensation])
    corners = [layer.corner for layer in layers]
    images = [layer.image.copy() for layer in layers]
    masks = [layer.mask.copy() for layer in layers]
    compensator.feed(corners=corners, images=images, masks=masks)
    output: list[WarpedLayer] = []
    for pos, layer in enumerate(layers):
        image = layer.image.copy()
        compensator.apply(pos, layer.corner, image, layer.mask)
        output.append(WarpedLayer(image, layer.mask.copy(), layer.corner, layer.index))
    return output


def _distance_seams(layers: list[WarpedLayer]) -> list[np.ndarray]:
    width = max(layer.corner[0] + layer.mask.shape[1] for layer in layers)
    height = max(layer.corner[1] + layer.mask.shape[0] for layer in layers)
    best = np.full((height, width), -1.0, dtype=np.float32)
    winner = np.full((height, width), -1, dtype=np.int16)

    for idx, layer in enumerate(layers):
        x, y = layer.corner
        dist = cv2.distanceTransform((layer.mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
        region_best = best[y:y + dist.shape[0], x:x + dist.shape[1]]
        region_winner = winner[y:y + dist.shape[0], x:x + dist.shape[1]]
        update = (layer.mask > 0) & (dist > region_best)
        region_best[update] = dist[update]
        region_winner[update] = idx

    masks: list[np.ndarray] = []
    for idx, layer in enumerate(layers):
        x, y = layer.corner
        local_winner = winner[y:y + layer.mask.shape[0], x:x + layer.mask.shape[1]]
        masks.append(
            np.where((layer.mask > 0) & (local_winner == idx), 255, 0).astype(np.uint8)
        )
    return masks


def find_seams(layers: list[WarpedLayer], cfg: PanoramaConfig) -> list[WarpedLayer]:
    if cfg.seam_finder == "none" or len(layers) < 2:
        return layers
    masks = [layer.mask.copy() for layer in layers]
    if cfg.seam_finder == "distance":
        seam_masks = _distance_seams(layers)
    else:
        cost = "COST_COLOR" if cfg.seam_finder == "graphcut_color" else "COST_COLOR_GRAD"
        finder = cv2.detail_GraphCutSeamFinder(cost)
        try:
            result = finder.find(
                [layer.image.astype(np.float32) for layer in layers],
                [layer.corner for layer in layers],
                masks,
            )
            seam_masks = []
            for item in result:
                if hasattr(item, "get"):
                    item = item.get()
                seam_masks.append(np.where(np.asarray(item) > 0, 255, 0).astype(np.uint8))
        except (cv2.error, TypeError):
            seam_masks = _distance_seams(layers)

    return [
        WarpedLayer(layer.image, mask, layer.corner, layer.index)
        for layer, mask in zip(layers, seam_masks)
    ]


def blend_layers(
    layers: list[WarpedLayer],
    canvas_size: tuple[int, int],
    cfg: PanoramaConfig,
) -> tuple[np.ndarray, np.ndarray]:
    width, height = canvas_size
    if cfg.blender == "multiband":
        blender = cv2.detail_MultiBandBlender()
        blender.setNumBands(int(cfg.multiband_levels))
    elif cfg.blender == "feather":
        blender = cv2.detail_FeatherBlender(float(cfg.feather_sharpness))
    else:
        raise ValueError(f"Blender không hợp lệ: {cfg.blender}")
    blender.prepare((0, 0, width, height))
    for layer in layers:
        blender.feed(layer.image.astype(np.int16), layer.mask, layer.corner)
    result, result_mask = blender.blend(None, None)
    return (
        np.clip(result, 0, 255).astype(np.uint8),
        np.where(result_mask > 0, 255, 0).astype(np.uint8),
    )
