# Pipeline kỹ thuật

1. Resize ảnh và chiếu plane/cylindrical/spherical.
2. Harris response trên Gaussian scale-space.
3. Chọn scale bằng cực đại Laplacian chuẩn hóa.
4. NMS và Adaptive Non-Maximal Suppression (ANMS).
5. SIFT descriptor tại keypoint Harris–Laplace.
6. KNN matching, Lowe ratio test và mutual check.
7. USAC-MAGSAC/RANSAC ước lượng Homography.
8. Kiểm tra hình học của Homography và loại cặp sai.
9. Xây overlap graph, chọn thành phần liên thông lớn nhất.
10. Maximum-spanning tree và chọn ảnh tham chiếu ở tâm đồ thị.
11. Kiểm tra canvas; tự bỏ nhánh hình học bất thường thay vì để canvas bị nổ.
12. Warp ảnh, exposure compensation, GraphCut/distance seam.
13. Multi-band blending và smart crop.

Project không sử dụng deep learning, PyTorch, LightGlue hoặc Bundle Adjustment phi tuyến.
