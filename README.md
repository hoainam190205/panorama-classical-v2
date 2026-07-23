# Panorama Classical V2

Project ghép panorama đa ảnh bằng Computer Vision cổ điển, không dùng học sâu.

## Điểm chính

- Harris–Laplace + ANMS thay cho việc chỉ đặt `nfeatures`.
- SIFT descriptor, KNN, Lowe ratio và mutual matching.
- USAC-MAGSAC/RANSAC và kiểm tra Homography.
- Overlap graph, tự xác định quan hệ ảnh, không bắt buộc nhập đúng thứ tự.
- Cơ chế an toàn tự loại nhánh hình học bất thường để tránh canvas hàng trăm megapixel.
- Exposure compensation, GraphCut seam, Multi-band blending và smart crop.
- Có CLI và Streamlit web app.

## 1. Tạo môi trường mới trên Windows

```cmd
conda create -n panorama-classical python=3.11 -y
conda activate panorama-classical
cd /d D:\XLA\panorama_classical_v2
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 2. Chuẩn bị dataset

Project không tự tải dataset. Tải OpenPano example data từ trang Release chính thức:

- Release: https://github.com/ppwwyyxx/OpenPano/releases/tag/0.1
- Tải trực tiếp: https://github.com/ppwwyyxx/OpenPano/releases/download/0.1/example-data.tgz
- Repository: https://github.com/ppwwyyxx/OpenPano

Giải nén, rồi đặt các scene trong `data/OpenPano/` hoặc giữ ở vị trí khác.

Mỗi scene là một thư mục chứa ít nhất 2 ảnh.

## 3. Liệt kê scene

```cmd
python -m panorama.cli --list-scenes data
```

## 4. Chạy CLI

```cmd
python -m panorama.cli ^
  --input "data\OpenPano\flower" ^
  --output "outputs\flower.jpg" ^
  --projection cylindrical ^
  --max-width 1000 ^
  --anms-radius 20 ^
  --lowe-ratio 0.75 ^
  --ransac 3 ^
  --seam graphcut_color_grad ^
  --bands 5 ^
  --crop soft
```

Nếu scene khó, thử cấu hình chặt hơn:

```cmd
python -m panorama.cli ^
  --input "DUONG_DAN_SCENE" ^
  --output "outputs\result.jpg" ^
  --projection cylindrical ^
  --max-width 800 ^
  --anms-radius 24 ^
  --lowe-ratio 0.70 ^
  --ransac 2.5
```

## 5. Chạy web app

```cmd
python -m streamlit run app.py
```

## 6. File kết quả

CLI tạo:

- ảnh panorama `.jpg`;
- file `.metrics.json` gồm số keypoint, inlier ratio, symmetric error, canvas, viền đen và thời gian từng bước.

## Ghi chú

- Không trộn ảnh thuộc các scene khác nhau.
- Ảnh cần overlap đủ rõ, thường từ 30–60%.
- `keypoint_safety_cap` chỉ là giới hạn RAM, không phải tiêu chí phát hiện keypoint.
