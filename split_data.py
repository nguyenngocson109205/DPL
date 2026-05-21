import os
import random
import shutil

# 1. Đường dẫn tuyệt đối tới các thư mục
SOURCE_IMAGES = r"C:\Users\nguye\Downloads\demopPig\all_images"
SOURCE_LABELS = r"C:\Users\nguye\Downloads\demopPig\all_labels"
DEST_DIR = r"C:\Users\nguye\Downloads\demopPig\dataset_heo"

# 2. Xây dựng doanh trại nếu chưa có
folders = ['train', 'val', 'test']
for folder in folders:
    os.makedirs(os.path.join(DEST_DIR, 'images', folder), exist_ok=True)
    os.makedirs(os.path.join(DEST_DIR, 'labels', folder), exist_ok=True)

# 3. Gom quân (Lấy danh sách các file ảnh)
image_files = [f for f in os.listdir(SOURCE_IMAGES) if f.endswith('.jpg')]
file_names = [os.path.splitext(f)[0] for f in image_files]

# Trộn đều đội hình ngẫu nhiên (Rất quan trọng để AI không học vẹt theo thứ tự video)
random.seed(42) # Cố định seed để nếu bạn có chạy lại code 2 lần, nó không bị xáo trộn lung tung
random.shuffle(file_names)

# 4. Tính toán quân số (70% - 20% - 10%)
total = len(file_names)
train_end = int(total * 0.7)
val_end = int(total * 0.9) # 70% + 20%

train_names = file_names[:train_end]
val_names = file_names[train_end:val_end]
test_names = file_names[val_end:]

print(f"Tổng quân số: {total} | Train: {len(train_names)} | Val: {len(val_names)} | Test: {len(test_names)}")

# 5. Lệnh điều quân
def move_files(name_list, split_type):
    for name in name_list:
        # Copy ảnh
        shutil.copy(os.path.join(SOURCE_IMAGES, name + '.jpg'),
                    os.path.join(DEST_DIR, 'images', split_type, name + '.jpg'))
        # Copy nhãn
        shutil.copy(os.path.join(SOURCE_LABELS, name + '.txt'),
                    os.path.join(DEST_DIR, 'labels', split_type, name + '.txt'))

print("Đang điều quân vào doanh trại...")
move_files(train_names, 'train')
move_files(val_names, 'val')
move_files(test_names, 'test')
print("Hoàn tất 100%! Dữ liệu đã theo chuẩn YOLO sẵn sàng nghênh chiến.")