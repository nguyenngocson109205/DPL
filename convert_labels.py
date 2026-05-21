import os
import cv2

# 1. Đường dẫn file nhãn (Trong ảnh của bạn tên file là pig_1_gt)
# Mặc dù Windows ẩn đuôi, nhưng bản chất nó là file text nên vẫn phải thêm .txt
gt_file = r"C:\Users\nguye\Downloads\demopPig\gt\pig_1_gt.txt" 

# 2. Thư mục chứa 315 tấm ảnh lúc nãy
img_dir = r"C:\Users\nguye\Downloads\demopPig\all_images"

# 3. Thư mục chứa nhãn mới
label_dir = r"C:\Users\nguye\Downloads\demopPig\all_labels"
os.makedirs(label_dir, exist_ok=True)

print("Đang dịch thuật từ chuẩn MOT sang chuẩn YOLO...")

# Lấy 1 tấm ảnh ra để đo kích thước
sample_img_path = os.path.join(img_dir, "frame_000001.jpg")
img = cv2.imread(sample_img_path)
img_h, img_w = img.shape[:2]

# Đọc file nhãn gốc
with open(gt_file, 'r') as f:
    lines = f.readlines()

for line in lines:
    parts = line.strip().split(',')
    if len(parts) < 6:
        continue # Bỏ qua những dòng bị lỗi hoặc trống
    
    frame_id = int(parts[0]) 
    
    # Cột 3,4,5,6 (index 2,3,4,5)
    bb_left = float(parts[2])
    bb_top = float(parts[3])
    bb_width = float(parts[4])
    bb_height = float(parts[5])

    # TOÁN HỌC: Chuyển đổi sang hệ tọa độ YOLO (%)
    center_x = (bb_left + bb_width / 2) / img_w
    center_y = (bb_top + bb_height / 2) / img_h
    norm_width = bb_width / img_w
    norm_height = bb_height / img_h

    # Ép khung hình không bị tràn ra ngoài viền ảnh (từ 0.0 đến 1.0)
    center_x = max(0.0, min(1.0, center_x))
    center_y = max(0.0, min(1.0, center_y))
    norm_width = max(0.0, min(1.0, norm_width))
    norm_height = max(0.0, min(1.0, norm_height))

    # Mã 0 là class 'pig'
    yolo_line = f"0 {center_x:.6f} {center_y:.6f} {norm_width:.6f} {norm_height:.6f}\n"

    # Lưu vào file txt tương ứng 
    out_name = os.path.join(label_dir, f"frame_{frame_id:06d}.txt")
    with open(out_name, 'a') as out_f:
        out_f.write(yolo_line)

print("Hoàn tất xuất sắc! Bạn có thể kiểm tra thư mục 'all_labels'.")