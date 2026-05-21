from ultralytics import YOLO
import multiprocessing

def run_benchmark():
    # 1. Danh sách các đấu thủ tham gia võ đài
    models_to_test = {
        # Đã thi xong, khóa lại bằng dấu # để không phải chạy lại
        # "YOLOv8": "yolov8n.pt",   
        # "YOLOv10": "yolov10n.pt", 
        
        # ĐẤU THỦ CUỐI CÙNG XUẤT CHIẾN
        "YOLOv9": "yolov9t.pt"     
    }

    for name, weight in models_to_test.items():
        print(f"\n{'='*50}\nBẮT ĐẦU VÀO CHUỒNG HUẤN LUYỆN: {name}\n{'='*50}")
        
        # Khởi tạo mô hình
        model = YOLO(weight)
        
        # 2. Bắt đầu Train (Học)
        model.train(
            data=r"C:\Users\nguye\Downloads\demopPig\heo.yaml", 
            epochs=50, 
            imgsz=640, 
            device=0, 
            project="Benchmark_Heo", 
            name=f"Train_{name}",
            workers=0  # Vẫn giữ 0 luồng để Windows không dở chứng
        )
        
        # 3. Thi cuối kỳ (Validate) để lấy điểm số mAP
        print(f"\nĐang chấm điểm cho {name}...")
        metrics = model.val()
        print(f"\n---> KẾT QUẢ: Điểm mAP50-95 của {name} là: {metrics.box.map:.4f}\n")

    print("\n" + "="*50)
    print("ĐÃ HOÀN TẤT TOÀN BỘ GIẢI ĐẤU!")
    print("Hãy vào các thư mục 'Train_...' để lấy biểu đồ so sánh.")
    print("="*50)

if __name__ == '__main__':
    multiprocessing.freeze_support() 
    run_benchmark()