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

## 2. Dataset sử dụng

Project sử dụng hai bộ dữ liệu ảnh thật:

- **SVA Dataset**: dùng để kiểm tra khả năng ghép 2–3 ảnh trong các cảnh như tòa nhà, đồ vật, phòng và quán cafe.
- **SPHP Dataset**: dùng để kiểm tra nhiều loại cảnh khác nhau, ba phép chiếu `plane`, `cylindrical`, `spherical`, ảnh hưởng của Harris percentile và các trường hợp khó như `park`.

Không sử dụng OpenPano trong phiên bản này.

Mỗi scene phải là một thư mục riêng và chứa ít nhất hai ảnh có vùng chồng lấn.

Cấu trúc dữ liệu đề xuất:

```text
data/
├── SVA/
│   ├── building/
│   │   ├── a.jpg
│   │   ├── b.jpg
│   │   └── c.jpg
│   ├── clothes/
│   ├── sofa/
│   ├── room/
│   └── cafe/
│
└── SPHP/
    ├── building/
    ├── bridge/
    ├── campus/
    ├── disneysea/
    ├── carpark/
    ├── garden/
    ├── railtracks/
    ├── street/
    ├── temple/
    └── park/
```

Lưu ý:

- Không trộn ảnh của nhiều scene vào cùng một thư mục.
- Tên file không quyết định thứ tự ghép; pipeline sẽ kiểm tra overlap giữa các cặp ảnh.
- Ảnh nên có vùng chồng lấn đủ rõ, thường khoảng 30–60%.

## 3. Liệt kê các scene có trong project

Liệt kê toàn bộ scene:

```cmd
python -m panorama.cli --list-scenes data
```

Liệt kê riêng SVA:

```cmd
python -m panorama.cli --list-scenes data\SVA
```

Liệt kê riêng SPHP:

```cmd
python -m panorama.cli --list-scenes data\SPHP
```

## 4. Chạy bằng CLI

### 4.1. SVA — building

Scene `building` cần giảm Harris percentile để ghép đủ ba ảnh:

```cmd
python -m panorama.cli ^
  --input "data\SVA\building" ^
  --output "outputs\SVA_building.jpg" ^
  --projection plane ^
  --max-width 1000 ^
  --harris-percentile 97.5 ^
  --anms-radius 20 ^
  --lowe-ratio 0.75 ^
  --ransac 3 ^
  --seam graphcut_color_grad ^
  --bands 5 ^
  --crop soft
```

### 4.2. SVA — clothes, sofa hoặc cafe

Các scene này thường ghép được với cấu hình mặc định:

```cmd
python -m panorama.cli ^
  --input "data\SVA\clothes" ^
  --output "outputs\SVA_clothes.jpg" ^
  --projection plane ^
  --max-width 1000 ^
  --harris-percentile 98.5 ^
  --anms-radius 20 ^
  --lowe-ratio 0.75 ^
  --ransac 3 ^
  --seam graphcut_color_grad ^
  --bands 5 ^
  --crop soft
```

Có thể thay `clothes` bằng `sofa` hoặc `cafe`.

### 4.3. SVA — room

`room` là scene khó hơn, cần cấu hình linh hoạt hơn:

```cmd
python -m panorama.cli ^
  --input "data\SVA\room" ^
  --output "outputs\SVA_room.jpg" ^
  --projection plane ^
  --max-width 700 ^
  --harris-percentile 97.5 ^
  --anms-radius 16 ^
  --lowe-ratio 0.78 ^
  --ransac 4 ^
  --seam graphcut_color_grad ^
  --bands 5 ^
  --crop soft
```

### 4.4. SPHP — scene dùng tham số mặc định

Ví dụ với `carpark`:

```cmd
python -m panorama.cli ^
  --input "data\SPHP\carpark" ^
  --output "outputs\SPHP_carpark.jpg" ^
  --projection plane ^
  --max-width 1000 ^
  --harris-percentile 98.5 ^
  --anms-radius 20 ^
  --lowe-ratio 0.75 ^
  --ransac 3 ^
  --seam graphcut_color_grad ^
  --bands 5 ^
  --crop soft
```

Các scene `garden`, `railtracks` và `temple` cũng có thể bắt đầu với cấu hình này.

### 4.5. SPHP — scene cần giảm Harris percentile

Ví dụ với `campus`:

```cmd
python -m panorama.cli ^
  --input "data\SPHP\campus" ^
  --output "outputs\SPHP_campus.jpg" ^
  --projection plane ^
  --max-width 1000 ^
  --harris-percentile 97.5 ^
  --anms-radius 20 ^
  --lowe-ratio 0.75 ^
  --ransac 3 ^
  --seam graphcut_color_grad ^
  --bands 5 ^
  --crop soft
```

Nếu một scene chỉ ghép được một phần ảnh, giữ nguyên các tham số khác và thử giảm Harris percentile theo thứ tự:

```text
98.5 → 98.0 → 97.5 → 97.0 → 96.5 → 96.0 → 95.5
```

Dừng ở giá trị cao nhất vẫn ghép đủ ảnh. Không nên giảm quá thấp vì có thể làm tăng keypoint yếu, outlier và thời gian matching.

## 5. Chạy bằng Streamlit web app

```cmd
python -m streamlit run app.py
```

Trình duyệt thường mở tại:

```text
http://localhost:8501
```

Quy trình sử dụng:

1. Tải lên ít nhất hai ảnh thuộc cùng một scene.
2. Chọn phép chiếu `plane`, `cylindrical` hoặc `spherical`.
3. Điều chỉnh Harris percentile khi số ảnh được ghép chưa đủ.
4. Chạy pipeline.
5. Quan sát keypoint, good matches, RANSAC inliers, overlap graph và panorama cuối.
6. Kiểm tra các chỉ số định lượng trước khi kết luận kết quả thành công.

## 6. Ý nghĩa các tham số chính

| Tham số | Tác động chính |
|---|---|
| `harris-percentile` | Cao: ít keypoint, nhanh hơn nhưng có thể thiếu điểm overlap. Thấp: nhiều keypoint hơn nhưng chậm và dễ tăng outlier. |
| `anms-radius` | Nhỏ: giữ nhiều điểm gần nhau. Lớn: điểm phân bố đều hơn nhưng có thể thiếu keypoint. |
| `lowe-ratio` | Thấp: lọc match nghiêm, ít match nhưng sạch. Cao: nhiều match hơn nhưng dễ giữ match mơ hồ. |
| `ransac` | Nhỏ: lọc hình học nghiêm. Lớn: nhiều inlier hơn nhưng có thể tăng sai số. |
| `projection` | `plane` phù hợp ảnh góc nhìn hẹp; `cylindrical` và `spherical` phù hợp panorama góc rộng hơn. |
| `bands` | Số mức Multi-band blending; tăng mức có thể làm seam mượt hơn nhưng tốn thời gian hơn. |
| `crop` | `bbox` giữ nhiều nội dung; `soft` cân bằng; `strict` giảm viền đen mạnh hơn nhưng có thể cắt mất nội dung. |

## 7. File kết quả

CLI tạo hai file chính:

```text
outputs/<ten_scene>.jpg
outputs/<ten_scene>.metrics.json
```

File metrics chứa các thông tin như:

- số ảnh đầu vào và số ảnh được ghép;
- số keypoint trung bình;
- số cạnh trong overlap graph;
- số good matches và inliers;
- inlier ratio;
- symmetric transfer error;
- kích thước canvas;
- tỉ lệ viền đen và vùng bị crop;
- thời gian xử lý từng bước.

## 8. Pipeline xử lý

```text
Ảnh đầu vào
→ Resize và projection
→ Harris–Laplace đa tỉ lệ
→ Non-Maximum Suppression
→ ANMS phân bố keypoint
→ SIFT descriptor
→ KNN + Lowe Ratio Test + mutual matching
→ USAC-MAGSAC/RANSAC
→ Homography và overlap graph
→ Chọn ảnh tham chiếu, ghép theo maximum-spanning tree
→ Exposure compensation
→ GraphCut seam
→ Multi-band blending
→ Smart Crop
```

Pipeline không sử dụng `cv2.Stitcher` như một hộp đen. Các bước chính được tách riêng để có thể quan sát ảnh trung gian và khảo sát tham số.

## 9. Kết quả và giới hạn

Project đã được kiểm thử trên SVA và SPHP:

- Có thể ghép nhiều ảnh mà không bắt buộc nhập đúng thứ tự.
- Harris percentile thích nghi giúp bổ sung keypoint ở vùng overlap khi cấu hình mặc định chưa đủ.
- GraphCut seam và Multi-band blending giúp giảm đường nối và ghosting nhìn thấy được.
- Smart Crop giúp giảm viền đen sau khi warp.

Các giới hạn còn lại:

- Không bảo đảm thành công khi overlap quá nhỏ.
- Homography toàn cục có thể thất bại khi parallax lớn.
- Vật thể chuyển động có thể xuất hiện lặp hoặc tạo ghosting.
- Scene `park` trong SPHP vẫn là trường hợp khó và có thể không ghép được dù đã giảm Harris percentile.
- Smart Crop chỉ xử lý viền đen, không sửa được Homography sai.

## 10. Ghi chú khi đưa dataset lên GitHub

Nếu repository có chứa thư mục `data/`, cần ghi rõ nguồn dataset trong báo cáo và README. Không đưa thêm các file nén `.zip`, `.tgz` hoặc ảnh kết quả dư thừa nếu đã có dữ liệu giải nén.

Cấu trúc repository nên giữ gọn:

```text
panorama_classical_v2/
├── app.py
├── requirements.txt
├── README.md
├── panorama/
├── data/
│   ├── SVA/
│   └── SPHP/
├── experiments/
└── outputs/
```

`outputs/` có thể được bỏ qua bằng `.gitignore` nếu không cần lưu kết quả chạy trên GitHub.
