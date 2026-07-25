from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from .config import PanoramaConfig
from .pipeline import IMAGE_EXTENSIONS, load_images_from_folder, stitch_images


def find_scene_directories(root: Path) -> list[Path]:
    if not root.exists():
        return []
    counts: dict[Path, int] = {}
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            counts[path.parent] = counts.get(path.parent, 0) + 1
    return sorted(path for path, count in counts.items() if count >= 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Panorama Classical V2 CLI")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--input", help="Thư mục chứa ảnh của một scene")
    action.add_argument("--list-scenes", metavar="ROOT", help="Liệt kê các scene có ít nhất 2 ảnh")
    parser.add_argument("--output", default="outputs/panorama.jpg")
    parser.add_argument("--projection", choices=["plane", "cylindrical", "spherical"], default="cylindrical")
    parser.add_argument("--max-width", type=int, default=1000)
    parser.add_argument("--harris-percentile", type=float, default=98.5)
    parser.add_argument("--anms-radius", type=float, default=20.0)
    parser.add_argument("--lowe-ratio", type=float, default=0.75)
    parser.add_argument("--ransac", type=float, default=3.0)
    parser.add_argument("--exposure",
    choices=["none", "gain", "gain_blocks"],
    default="gain_blocks",
    help="Bù chênh lệch ánh sáng giữa các ảnh")
    parser.add_argument("--seam", choices=["none", "distance", "graphcut_color", "graphcut_color_grad"], default="graphcut_color_grad")
    parser.add_argument("--bands", type=int, default=5)
    parser.add_argument("--crop", choices=["bbox", "soft", "strict"], default="soft")
    args = parser.parse_args()

    if args.list_scenes:
        scenes = find_scene_directories(Path(args.list_scenes))
        if not scenes:
            print(f"Không tìm thấy scene có ít nhất 2 ảnh trong: {args.list_scenes}")
        else:
            print(f"Các scene trong {args.list_scenes}:")
            for scene in scenes:
                print(f"  {scene}")
        return

    cfg = PanoramaConfig(
        projection=args.projection,
        max_width=args.max_width,
        harris_percentile=args.harris_percentile,
        anms_radius=args.anms_radius,
        lowe_ratio=args.lowe_ratio,
        ransac_threshold=args.ransac,
        exposure_compensation=args.exposure,
        seam_finder=args.seam,
        multiband_levels=args.bands,
        crop_mode=args.crop,
    )
    images, names = load_images_from_folder(args.input)
    result = stitch_images(images, names, cfg)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), result.panorama):
        raise RuntimeError(f"Không ghi được file: {output}")
    metrics_path = output.with_suffix(".metrics.json")
    metrics_path.write_text(
        json.dumps(
            {
                "metrics": result.metrics,
                "timings": result.timings,
                "pairs": result.pair_table,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved panorama: {output}")
    print(f"Saved metrics: {metrics_path}")
    print(json.dumps(result.metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
