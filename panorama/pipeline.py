from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from .compose import (
    apply_exposure_compensation,
    blend_layers,
    find_seams,
    mean_overlap_luminance_difference,
    warp_layers,
)
from .config import PanoramaConfig
from .crop import crop_panorama
from .features import detect_harris_laplace, draw_keypoints, keypoint_coverage
from .graph import (
    choose_reference,
    initial_global_transforms,
    largest_connected_component,
    prune_to_safe_canvas,
)
from .matching import draw_pair_matches, estimate_pair
from .models import FeatureSet, PanoramaResult, PreparedImage
from .projection import project_image, resize_keep_aspect
from .visualization import draw_overlap_graph


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _prepare(
    images: list[np.ndarray],
    names: list[str],
    cfg: PanoramaConfig,
) -> list[PreparedImage]:
    prepared: list[PreparedImage] = []
    for index, (image, name) in enumerate(zip(images, names)):
        if image is None or image.ndim != 3:
            raise ValueError(f"Ảnh {name} không hợp lệ")
        resized, scale = resize_keep_aspect(image, cfg.max_width)
        projected, mask = project_image(resized, cfg.projection, cfg.focal_scale)
        gray = cv2.cvtColor(projected, cv2.COLOR_BGR2GRAY)
        prepared.append(
            PreparedImage(index, name, image, projected, gray, mask, scale)
        )
    return prepared


def stitch_images(
    images: list[np.ndarray],
    names: list[str] | None = None,
    cfg: PanoramaConfig | None = None,
) -> PanoramaResult:
    cfg = cfg or PanoramaConfig()
    cfg.validate()
    if len(images) < 2:
        raise ValueError("Cần ít nhất 2 ảnh")
    names = names or [f"image_{i + 1:02d}.jpg" for i in range(len(images))]
    if len(names) != len(images):
        raise ValueError("Số tên ảnh không khớp số ảnh")

    timings: dict[str, float] = {}
    total_start = time.perf_counter()

    start = time.perf_counter()
    prepared = _prepare(images, names, cfg)
    timings["01_prepare_projection"] = time.perf_counter() - start

    start = time.perf_counter()
    features: list[FeatureSet] = [
        detect_harris_laplace(item.gray, item.valid_mask, cfg)
        for item in prepared
    ]
    timings["02_harris_laplace_anms_sift"] = time.perf_counter() - start
    if any(len(feature.keypoints) < 4 for feature in features):
        raise RuntimeError("Có ảnh không đủ keypoint để ghép")

    start = time.perf_counter()
    pairs = []
    rejected_pairs = 0
    for i in range(len(prepared)):
        for j in range(i + 1, len(prepared)):
            pair = estimate_pair(
                i,
                j,
                features[i],
                features[j],
                prepared[i].image.shape[:2],
                prepared[j].image.shape[:2],
                cfg,
            )
            if pair is None:
                rejected_pairs += 1
            else:
                pairs.append(pair)
    timings["03_pairwise_matching_ransac"] = time.perf_counter() - start
    if not pairs:
        raise RuntimeError("Không tìm được cặp ảnh overlap đáng tin cậy")

    component = largest_connected_component(len(prepared), pairs)
    component_pairs = [
        pair for pair in pairs if pair.i in component and pair.j in component
    ]
    if len(component) < 2:
        raise RuntimeError("Đồ thị overlap không có thành phần liên thông đủ lớn")
    reference = choose_reference(component, component_pairs)

    start = time.perf_counter()
    transforms, parent = initial_global_transforms(component, reference, component_pairs)
    safe_component, geometry_metrics = prune_to_safe_canvas(
        prepared,
        component,
        reference,
        transforms,
        parent,
        cfg,
    )
    component_pairs = [
        pair
        for pair in component_pairs
        if pair.i in safe_component and pair.j in safe_component
    ]
    timings["04_overlap_graph_and_global_transforms"] = time.perf_counter() - start

    start = time.perf_counter()
    layers, union_mask, canvas_size = warp_layers(
        prepared,
        safe_component,
        transforms,
        cfg,
    )
    timings["05_warp"] = time.perf_counter() - start

    overlap_luminance_before = (
    mean_overlap_luminance_difference(layers)
)

    start = time.perf_counter()
    compensated = apply_exposure_compensation(layers, cfg)
    timings["06_exposure_compensation"] = (
    time.perf_counter() - start
)

    overlap_luminance_after = (
    mean_overlap_luminance_difference(compensated)
)

    start = time.perf_counter()
    seam_layers = find_seams(compensated, cfg)
    timings["07_seam_finding"] = time.perf_counter() - start

    start = time.perf_counter()
    raw_panorama, blend_mask = blend_layers(seam_layers, canvas_size, cfg)
    timings["08_multiband_blending"] = time.perf_counter() - start

    valid_mask = np.maximum(union_mask, blend_mask)
    start = time.perf_counter()
    panorama, crop_mask, crop_metrics, crop_box = crop_panorama(
        raw_panorama,
        valid_mask,
        cfg.crop_mode,
        cfg.crop_margin,
    )
    timings["09_smart_crop"] = time.perf_counter() - start

    selected_features = [features[idx] for idx in safe_component]
    selected_prepared = [prepared[idx] for idx in safe_component]
    keypoint_counts = [len(feature.keypoints) for feature in selected_features]
    coverages = [
        keypoint_coverage(feature.points, item.gray.shape)
        for feature, item in zip(selected_features, selected_prepared)
    ]
    total_inliers = sum(pair.inliers for pair in component_pairs)
    weighted_error = sum(
        pair.symmetric_error * pair.inliers for pair in component_pairs
    ) / max(total_inliers, 1)

    metrics = {
        "input_images": len(images),
        "stitched_images": len(safe_component),
        "discarded_images": len(images) - len(safe_component),
        "projection": cfg.projection,
        "exposure_compensation": cfg.exposure_compensation,
        "seam_finder": cfg.seam_finder,
        "blender": cfg.blender,
        "multiband_levels": cfg.multiband_levels,

        "overlap_luminance_difference_before": float(
            overlap_luminance_before
        ),
        "overlap_luminance_difference_after": float(
            overlap_luminance_after
        ),
        "reference_image": prepared[reference].name,
        "accepted_graph_edges": len(component_pairs),
        "rejected_pair_tests": rejected_pairs,
        "mean_keypoints_per_image": float(np.mean(keypoint_counts)),
        "min_keypoints": int(np.min(keypoint_counts)),
        "max_keypoints": int(np.max(keypoint_counts)),
        "mean_keypoint_coverage": float(np.mean(coverages)),
        "mean_inlier_ratio": float(np.mean([pair.inlier_ratio for pair in component_pairs])),
        "weighted_symmetric_error_px": float(weighted_error),
        "canvas_width": int(canvas_size[0]),
        "canvas_height": int(canvas_size[1]),
        **geometry_metrics,
        **crop_metrics,
    }

    pair_table = [
        {
            "image_i": prepared[pair.i].name,
            "image_j": prepared[pair.j].name,
            "matches": len(pair.matches),
            "inliers": pair.inliers,
            "inlier_ratio": pair.inlier_ratio,
            "symmetric_error_px": pair.symmetric_error,
            "confidence": pair.confidence,
            "seconds": pair.elapsed_seconds,
        }
        for pair in component_pairs
    ]

    best_pair = max(component_pairs, key=lambda pair: pair.confidence)
    match_vis, inlier_vis = draw_pair_matches(
        prepared[best_pair.i].image,
        prepared[best_pair.j].image,
        features[best_pair.i],
        features[best_pair.j],
        best_pair,
        cfg.max_matches_to_draw,
    )
    intermediates = {
        "prepared_images": [item.image for item in prepared],
        "valid_masks": [item.valid_mask for item in prepared],
        "keypoint_images": [
            draw_keypoints(item.image, feature)
            for item, feature in zip(prepared, features)
        ],
        "overlap_graph": draw_overlap_graph(
            prepared,
            safe_component,
            component_pairs,
            reference,
        ),
        "best_pair_matches": match_vis,
        "best_pair_inliers": inlier_vis,
        "best_pair_names": (prepared[best_pair.i].name, prepared[best_pair.j].name),
        "warped_layers": [layer.image for layer in layers],
        "warped_before_exposure": [layer.image for layer in layers],
        "warped_after_exposure": [layer.image for layer in compensated],
        "seam_masks": [layer.mask for layer in seam_layers],
        "raw_panorama": raw_panorama,
        "crop_mask": crop_mask,
        "crop_box": crop_box,
    }
    timings["total"] = time.perf_counter() - total_start
    return PanoramaResult(
        panorama=panorama,
        raw_panorama=raw_panorama,
        valid_mask=valid_mask,
        metrics=metrics,
        pair_table=pair_table,
        timings=timings,
        intermediates=intermediates,
        selected_indices=safe_component,
        reference_index=reference,
    )


def load_images_from_folder(folder: str | Path) -> tuple[list[np.ndarray], list[str]]:
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"Không tồn tại thư mục ảnh: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Input không phải thư mục: {root}")
    paths = sorted(
        path
        for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    images: list[np.ndarray] = []
    names: list[str] = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is not None:
            images.append(image)
            names.append(path.name)
    if len(images) < 2:
        raise RuntimeError(f"Thư mục {root} không có đủ 2 ảnh hợp lệ")
    return images, names
