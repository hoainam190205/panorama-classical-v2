from __future__ import annotations

import json

import cv2
import numpy as np
import streamlit as st

from panorama import PanoramaConfig, stitch_images


st.set_page_config(page_title="Panorama Classical V2", layout="wide")
st.title("Panorama Classical V2")
st.caption("Harris–Laplace + ANMS + SIFT + KNN/Lowe + RANSAC + overlap graph + seam + multi-band blending")

with st.sidebar:
    st.header("Tham số")
    projection = st.selectbox("Projection", ["cylindrical", "spherical", "plane"])
    max_width = st.slider("Max width", 500, 1800, 1000, 100)
    harris_percentile = st.slider("Harris percentile", 95.0, 99.5, 98.5, 0.5)
    anms_radius = st.slider("ANMS radius", 8.0, 40.0, 20.0, 2.0)
    lowe_ratio = st.slider("Lowe ratio", 0.60, 0.90, 0.75, 0.01)
    ransac = st.slider("RANSAC threshold (px)", 1.0, 8.0, 3.0, 0.5)
    exposure = st.selectbox(
    "Exposure compensation",
    ["gain_blocks", "gain", "none"],
    help=(
        "none: không bù sáng; "
        "gain: một hệ số cho mỗi ảnh; "
        "gain_blocks: bù sáng thích nghi theo từng vùng."
    ))
    seam = st.selectbox("Seam finder", ["graphcut_color_grad", "graphcut_color", "distance", "none"])
    bands = st.slider("Multi-band levels", 1, 8, 5)
    crop_mode = st.selectbox("Crop", ["soft", "bbox", "strict"])

uploads = st.file_uploader(
    "Chọn ít nhất 2 ảnh thuộc cùng một scene",
    type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"],
    accept_multiple_files=True,
)

if uploads:
    preview_cols = st.columns(min(4, len(uploads)))
    images = []
    names = []
    for index, upload in enumerate(uploads):
        data = np.frombuffer(upload.getvalue(), dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is not None:
            images.append(image)
            names.append(upload.name)
            with preview_cols[index % len(preview_cols)]:
                st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption=upload.name, use_container_width=True)

    if st.button("Ghép panorama", type="primary", disabled=len(images) < 2):
        cfg = PanoramaConfig(
            projection=projection,
            max_width=max_width,
            harris_percentile=harris_percentile,
            anms_radius=anms_radius,
            lowe_ratio=lowe_ratio,
            ransac_threshold=ransac,
            exposure_compensation=exposure,
            seam_finder=seam,
            multiband_levels=bands,
            crop_mode=crop_mode,
        )
        try:
            with st.spinner("Đang phát hiện keypoint, matching và ghép ảnh..."):
                result = stitch_images(images, names, cfg)
        except Exception as exc:
            st.exception(exc)
        else:
            st.success("Ghép ảnh hoàn tất")
            st.image(cv2.cvtColor(result.panorama, cv2.COLOR_BGR2RGB), caption="Panorama cuối", use_container_width=True)
            ok, encoded = cv2.imencode(".jpg", result.panorama, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if ok:
                st.download_button("Tải panorama", encoded.tobytes(), "panorama.jpg", "image/jpeg")

            tab_metrics, tab_features, tab_graph, tab_matches, tab_warp = st.tabs(
                ["Metrics", "Keypoints", "Overlap graph", "Matches", "Warp & seam"]
            )
            with tab_metrics:
                st.json({"metrics": result.metrics, "timings": result.timings})
                st.dataframe(result.pair_table, use_container_width=True)
                st.download_button(
                    "Tải metrics JSON",
                    json.dumps({"metrics": result.metrics, "timings": result.timings, "pairs": result.pair_table}, ensure_ascii=False, indent=2),
                    "metrics.json",
                    "application/json",
                )
            with tab_features:
                for name, image in zip(names, result.intermediates["keypoint_images"]):
                    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption=name, use_container_width=True)
            with tab_graph:
                st.image(cv2.cvtColor(result.intermediates["overlap_graph"], cv2.COLOR_BGR2RGB), use_container_width=True)
            with tab_matches:
                st.image(cv2.cvtColor(result.intermediates["best_pair_matches"], cv2.COLOR_BGR2RGB), caption="Good matches", use_container_width=True)
                st.image(cv2.cvtColor(result.intermediates["best_pair_inliers"], cv2.COLOR_BGR2RGB), caption="RANSAC inliers", use_container_width=True)
            with tab_warp:
                st.subheader("Trước và sau bù sáng")

                before_layers = result.intermediates["warped_before_exposure"]
                after_layers = result.intermediates["warped_after_exposure"]
                seam_masks = result.intermediates["seam_masks"]

                for idx, (before, after, mask) in enumerate(
                    zip(before_layers, after_layers, seam_masks)
                ):
                    col1, col2, col3 = st.columns(3)

                    col1.image(
                        cv2.cvtColor(
                            before,
                            cv2.COLOR_BGR2RGB,
                        ),
                        caption=f"Layer {idx + 1} trước exposure",
                        use_container_width=True,
                    )

                    col2.image(
                        cv2.cvtColor(
                            after,
                            cv2.COLOR_BGR2RGB,
                        ),
                        caption=f"Layer {idx + 1} sau exposure",
                        use_container_width=True,
                    )

                    col3.image(
                        mask,
                        caption=f"Seam mask {idx + 1}",
                        use_container_width=True,
                    )

                st.image(
                    cv2.cvtColor(
                        result.raw_panorama,
                        cv2.COLOR_BGR2RGB,
                    ),
                    caption="Panorama trước crop",
                    use_container_width=True,
                )
