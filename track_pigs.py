from ultralytics import YOLO

# 1. Triệu hồi nhà vô địch YOLOv9 (Sửa lại đường dẫn tới file best.pt của bạn)
# Ví dụ: r"C:\Users\nguye\Downloads\demopPig\runs\detect\Train_YOLOv9\weights\best.pt"
model = YOLO(r"C:\Users\nguye\Downloads\demopPig\runs\detect\Benchmark_Heo\Train_YOLOv9\weights\best.pt")

# 2. Đường dẫn tới video gốc (Cái video mà hồi đầu mình lấy ra để cắt ảnh đó)
video_path = r"C:\Users\nguye\Downloads\demopPig\pig_1.mp4"

print("Đang khởi động hệ thống BoT-SORT Tracking...")

# 3. Kích hoạt Tracking
# tracker="botsort.yaml": Gọi thuật toán BoT-SORT
# save=True: Lưu lại video kết quả để chèn vào slide báo cáo
# conf=0.5: Chỉ nhận diện những con heo mà AI chắc chắn trên 50%
results = model.track(
    source=video_path,
    tracker="botsort.yaml", 
    conf=0.5,
    show=True,  # Bật cửa sổ xem trực tiếp
    save=True
)

print("Đã theo dõi xong! Video kết quả được lưu trong thư mục 'runs/detect/track'")