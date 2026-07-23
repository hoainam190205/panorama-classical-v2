from __future__ import annotations

import heapq
from collections import defaultdict

import cv2
import numpy as np

from .config import PanoramaConfig
from .models import PairMatch, PreparedImage


def largest_connected_component(num_images: int, pairs: list[PairMatch]) -> list[int]:
    adjacency: dict[int, list[int]] = defaultdict(list)
    for pair in pairs:
        adjacency[pair.i].append(pair.j)
        adjacency[pair.j].append(pair.i)
    seen: set[int] = set()
    components: list[list[int]] = []
    for node in range(num_images):
        if node in seen or node not in adjacency:
            continue
        stack = [node]
        seen.add(node)
        component: list[int] = []
        while stack:
            u = stack.pop()
            component.append(u)
            for v in adjacency[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        components.append(sorted(component))
    return max(components, key=len) if components else []


def choose_reference(component: list[int], pairs: list[PairMatch]) -> int:
    adjacency: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for pair in pairs:
        if pair.i in component and pair.j in component:
            cost = 1.0 / max(pair.confidence, 1e-6)
            adjacency[pair.i].append((pair.j, cost))
            adjacency[pair.j].append((pair.i, cost))

    def total_distance(source: int) -> float:
        distance = {node: float("inf") for node in component}
        distance[source] = 0.0
        heap = [(0.0, source)]
        while heap:
            dist, u = heapq.heappop(heap)
            if dist != distance[u]:
                continue
            for v, weight in adjacency[u]:
                candidate = dist + weight
                if candidate < distance[v]:
                    distance[v] = candidate
                    heapq.heappush(heap, (candidate, v))
        return sum(distance.values())

    return min(component, key=lambda node: (total_distance(node), node))


def initial_global_transforms(
    component: list[int],
    reference: int,
    pairs: list[PairMatch],
) -> tuple[dict[int, np.ndarray], dict[int, int | None]]:
    pair_map: dict[tuple[int, int], tuple[np.ndarray, float]] = {}
    adjacency: dict[int, list[int]] = defaultdict(list)
    for pair in pairs:
        if pair.i not in component or pair.j not in component:
            continue
        pair_map[(pair.i, pair.j)] = (pair.homography_i_to_j, pair.confidence)
        try:
            pair_map[(pair.j, pair.i)] = (
                np.linalg.inv(pair.homography_i_to_j),
                pair.confidence,
            )
        except np.linalg.LinAlgError:
            continue
        adjacency[pair.i].append(pair.j)
        adjacency[pair.j].append(pair.i)

    transforms = {reference: np.eye(3, dtype=np.float64)}
    parent: dict[int, int | None] = {reference: None}
    visited = {reference}
    heap: list[tuple[float, int, int]] = []
    for neighbor in adjacency[reference]:
        heapq.heappush(
            heap,
            (-pair_map[(reference, neighbor)][1], reference, neighbor),
        )

    while heap and len(visited) < len(component):
        _, u, v = heapq.heappop(heap)
        if v in visited:
            continue
        H_u_to_v = pair_map[(u, v)][0]
        try:
            transforms[v] = transforms[u] @ np.linalg.inv(H_u_to_v)
        except np.linalg.LinAlgError:
            continue
        transforms[v] /= transforms[v][2, 2]
        parent[v] = u
        visited.add(v)
        for nxt in adjacency[v]:
            if nxt not in visited:
                heapq.heappush(
                    heap,
                    (-pair_map[(v, nxt)][1], v, nxt),
                )

    missing = set(component) - set(transforms)
    if missing:
        raise RuntimeError(f"Không tạo được cây biến đổi cho ảnh: {sorted(missing)}")
    return transforms, parent


def _corners(shape: tuple[int, int], H: np.ndarray) -> np.ndarray:
    h, w = shape[:2]
    pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def _descendants(node: int, parent: dict[int, int | None], selected: set[int]) -> set[int]:
    removed = {node}
    changed = True
    while changed:
        changed = False
        for child, par in parent.items():
            if child in selected and par in removed and child not in removed:
                removed.add(child)
                changed = True
    return removed


def prune_to_safe_canvas(
    prepared: list[PreparedImage],
    component: list[int],
    reference: int,
    transforms: dict[int, np.ndarray],
    parent: dict[int, int | None],
    cfg: PanoramaConfig,
) -> tuple[list[int], dict[str, float | int]]:
    selected = set(component)
    removed_count = 0

    while len(selected) >= 2:
        corners: dict[int, np.ndarray] = {}
        scores: dict[int, float] = {}
        all_points: list[np.ndarray] = []
        valid = True
        for idx in sorted(selected):
            try:
                pts = _corners(prepared[idx].image.shape[:2], transforms[idx])
            except cv2.error:
                valid = False
                pts = np.full((4, 2), np.nan, dtype=np.float32)
            if not np.isfinite(pts).all():
                valid = False
            corners[idx] = pts
            if np.isfinite(pts).all():
                all_points.append(pts)
                bbox = pts.max(axis=0) - pts.min(axis=0)
                h, w = prepared[idx].image.shape[:2]
                warp_factor = max(
                    float(bbox[0]) / max(w, 1),
                    float(bbox[1]) / max(h, 1),
                )
                center = pts.mean(axis=0)
                scores[idx] = warp_factor + float(np.linalg.norm(center)) / max(w, h, 1)
                if warp_factor > cfg.max_global_warp_factor:
                    valid = False
            else:
                scores[idx] = float("inf")

        if all_points:
            stacked = np.vstack(all_points)
            span = stacked.max(axis=0) - stacked.min(axis=0)
            width, height = float(span[0]), float(span[1])
            mp = width * height / 1e6
            aspect = max(width / max(height, 1.0), height / max(width, 1.0))
        else:
            width = height = mp = aspect = float("inf")
            valid = False

        if (
            valid
            and width > 0
            and height > 0
            and mp <= cfg.max_canvas_megapixels
            and aspect <= cfg.max_canvas_aspect
        ):
            return sorted(selected), {
                "geometry_pruned_images": removed_count,
                "predicted_canvas_megapixels": float(mp),
                "predicted_canvas_aspect": float(aspect),
            }

        candidates = [idx for idx in selected if idx != reference]
        if not candidates:
            break
        worst = max(candidates, key=lambda idx: scores.get(idx, float("inf")))
        removed = _descendants(worst, parent, selected)
        selected -= removed
        removed_count += len(removed)

    raise RuntimeError(
        "Không tìm được thành phần ảnh có hình học ổn định. "
        "Hãy thử giảm Lowe ratio/RANSAC threshold hoặc chọn scene có overlap rõ hơn."
    )
