# Hệ thống Nhận diện và Theo dõi Động vật (Multi-Animal Detection & Tracking)

Dự án này xây dựng một đường ống (pipeline) Trí tuệ Nhân tạo hoàn chỉnh để tự động phát hiện và theo dõi hành vi của các cá thể động vật trong môi trường thực tế (lộn xộn, đông đúc, có vật cản). 

Dự án áp dụng phương pháp luận Benchmark để so sánh hiệu năng của các kiến trúc mạng Object Detection hàng đầu, sau đó tích hợp mô hình tối ưu nhất với thuật toán theo dõi đa đối tượng (BoT-SORT).

**Tác giả:** Nguyễn Võ Ngọc Sơn (Sinh viên chuyên ngành Trí tuệ Nhân tạo - Đại học FPT)

---

## 1. Tổng quan Dự án (Project Overview)

Quy trình MLOps của dự án được chia làm 3 giai đoạn chính:
1. **Data Preprocessing (Tiền xử lý):** Trích xuất khung hình từ video thô, chuyển đổi hệ tọa độ nhãn từ chuẩn MOT sang định dạng YOLO, phân chia tập dữ liệu.
2. **Model Benchmarking (Huấn luyện & Đánh giá):** Đưa 3 kiến trúc mạng tiên tiến nhất (YOLOv8, YOLOv9, YOLOv10) vào huấn luyện song song trên cùng một tập dữ liệu để tìm ra lõi thuật toán xuất sắc nhất.
3. **Multi-Object Tracking (Theo dõi Đối tượng):** Sử dụng mô hình vô địch kết hợp với hệ thống BoT-SORT để gán ID và theo dõi vết di chuyển của từng cá thể động vật.

---

## 2. Cấu trúc Mã nguồn (Scripts Description)

Dự án bao gồm 4 file mã nguồn Python (`.py`) được thiết kế chạy tuần tự:

### `1. convert_labels.py`
* **Nhiệm vụ:** Chuẩn hóa dữ liệu nhãn (Labels).
* **Chi tiết:** Bộ dữ liệu gốc (AnimalTrack) cung cấp file nhãn `gt.txt` theo định dạng MOT (tọa độ pixel tuyệt đối). Script này chứa thuật toán toán học để quy đổi toàn bộ tọa độ đó sang định dạng Normalize (tỉ lệ phần trăm) theo chuẩn đầu vào khắt khe của hệ sinh thái Ultralytics YOLO.

### `2. split_data.py`
* **Nhiệm vụ:** Xử lý Video và Phân bổ dữ liệu.
* **Chi tiết:** Dùng thư viện OpenCV đọc video dữ liệu, rã thành 315 khung hình (frames) độc lập. Sau đó, code sẽ xáo trộn ngẫu nhiên và tự động chia các cặp Ảnh - Nhãn vào 3 thư mục theo tỷ lệ chuẩn: Train (70%), Validate (20%), và Test (10%).

### `3. benchmark_models.py`
* **Nhiệm vụ:** Huấn luyện song song (Training) và chấm điểm (Val).
* **Chi tiết:** Khởi tạo "võ đài" để 3 thuật toán cùng tham gia học nhận diện đối tượng trong 50 epochs:
  * **YOLOv8 (v8n.pt):** Kiến trúc Anchor-Free cơ bản (Baseline).
  * **YOLOv9 (v9t.pt):** Kiến trúc giải quyết thắt nút cổ chai thông tin (PGI - Programmable Gradient Information).
  * **YOLOv10 (v10n.pt):** Kiến trúc tối ưu tốc độ bằng cách loại bỏ NMS (NMS-Free).
* *(Script có tích hợp `multiprocessing.freeze_support()` để tối ưu hóa đa luồng trên GPU RTX 4070 dưới môi trường Windows).*

### `4. track_pigs.py`
* **Nhiệm vụ:** Theo dõi và xuất video thành quả.
* **Chi tiết:** Tải trọng số tốt nhất (`best.pt`) của mô hình vô địch trong giai đoạn Benchmark. Kích hoạt thuật toán theo dõi động học **BoT-SORT** (`tracker="botsort.yaml"`) để đọc lại video gốc, khoanh vùng và gán một ID duy nhất cho mỗi cá thể. Giữ ổn định ID ngay cả khi các cá thể đi đè lên nhau. Xuất video `.avi` kết quả vào thư mục `runs/detect/track/`.

---

## 3. Kết quả Benchmark

Sau 50 vòng huấn luyện (Epochs) trên tập Validation nhỏ (63 ảnh), kết quả thu được như sau:

| Kiến trúc | Thuật toán đại diện | mAP@0.5:0.95 | Kết luận |
| :--- | :--- | :--- | :--- |
| Anchor-Free | YOLOv8n | **0.8010 (80.10%)** | Baseline (Ổn định) |
| PGI + GELAN | YOLOv9t | **0.8022 (80.22%)** | **Chiến thắng (Tối ưu nhất)** |
| NMS-Free | YOLOv10n | **0.7924 (79.24%)** | Nhanh nhưng kém chính xác hơn v9 |

**Nhận xét:** Với tập dữ liệu khó (môi trường bùn đất, chen lấn), kiến trúc PGI của **YOLOv9** thể hiện khả năng trích xuất và giữ lại đặc trưng vật thể xuất sắc nhất, vượt mức độ chính xác 80%.

---

## 4. Hướng dẫn Chạy Code (How to run)

Yêu cầu môi trường: Cài đặt Anaconda, Python 3.9+ và thư viện Ultralytics.

```bash
# 1. Kích hoạt môi trường ảo
conda activate heo_env

# 2. Cài đặt các thư viện phụ thuộc
pip install -r requirements.txt

# 3. Chạy lần lượt các script theo thứ tự:
python convert_labels.py
python split_data.py
python benchmark_models.py

# 4. Mở file track_pigs.py, cập nhật lại đường dẫn tuyệt đối của file best.pt rồi chạy:
python track_pigs.py
