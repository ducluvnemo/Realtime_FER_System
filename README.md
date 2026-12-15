# Realtime Facial Emotion Recognition System (FER2013)

Hệ thống nhận diện cảm xúc khuôn mặt realtime sử dụng **FER2013 dataset**, **MobileNetV3** và định dạng model **ONNX**.

## Tính năng

- Nhận diện **7 cảm xúc** (`Angry`, `Disgust`, `Fear`, `Happy`, `Neutral`, `Sad`, `Surprise`)
- Xử lý realtime từ webcam với MediaPipe Face Detection
- Hỗ trợ **Demo Mode** để chạy thử giao diện khi chưa có file `.onnx`
- Hỗ trợ upload ảnh tĩnh để kiểm tra
- Hiển thị xác suất phân bố cảm xúc, FPS và Inference Time
- Model ONNX nhẹ, chạy nhanh trên CPU với ONNX Runtime

## Yêu cầu

- Python 3.11+
- Webcam (nếu chạy chế độ realtime)
- Dataset FER2013 (tải từ Kaggle hoặc Hugging Face nếu tự huấn luyện lại)

## Hướng dẫn cài đặt

### 1. Clone repository
bash
git clone [https://github.com/ducluvnemo/Realtime_FER_System.git](https://github.com/ducluvnemo/Realtime_FER_System.git)
cd Realtime_FER_System
2. Cài đặt dependencies
Bash
py -3.11 -m pip install -r requirements.txt
3. Tải dataset FER2013 (nếu muốn tự train lại)
Option A: Từ Kaggle (Khuyên dùng - đã chia sẵn train/ và test/)

Tải dataset tại: https://www.kaggle.com/datasets/msambare/fer2013

Giải nén và sắp xếp theo cấu trúc:

Plaintext
Realtime_FER_System/
+-- data/
|   +-- train/
|   |   +-- angry/
|   |   +-- disgust/
|   |   +-- fear/
|   |   +-- happy/
|   |   +-- neutral/
|   |   +-- sad/
|   |   +-- surprise/
|   +-- test/
|       +-- angry/
|       +-- disgust/
|       +-- fear/
|       +-- happy/
|       +-- neutral/
|       +-- sad/
|       +-- surprise/
+-- train.py
+-- app.py
+-- models/
Option B: Từ Hugging Face

Tải dataset tại: https://huggingface.co/datasets/ashraq/fer2013-cleaned (hoặc mehmet-3emin/fer2013-cleaned)

Giải nén và sắp xếp vào thư mục data/ theo cấu trúc trên.

4. Huấn luyện model và xuất ONNX
Chạy script huấn luyện:

Bash
py -3.11 train.py
Thông số huấn luyện:

Epochs: 6

Batch Size: 64

Learning Rate: 1e-3

Model: MobileNetV3 Small

Input Size: 224 x 224 RGB

Output: ONNX format (models/emotion_mobilenetv3.onnx)

Khi hoàn tất, file model sẽ được lưu tại: models/emotion_mobilenetv3.onnx.

5. Chạy ứng dụng Streamlit
Bash
py -3.11 -m streamlit run app.py
Mở trình duyệt tại: http://localhost:8501

Cách sử dụng
Chế độ Realtime Webcam
Bỏ tích Demo Mode trên thanh bên trái nếu đã có models/emotion_mobilenetv3.onnx

Bấm Bật Camera

Hệ thống phát hiện khuôn mặt, dự đoán cảm xúc và hiển thị FPS, Inference Time cùng biểu đồ xác suất

Bấm Dừng Camera để ngắt luồng webcam

Chế độ Test ảnh tĩnh
Chọn tab Test ảnh tĩnh

Upload ảnh JPG/PNG

Hệ thống phân tích khuôn mặt và hiển thị kết quả dự đoán

Demo Mode
Nếu chưa có file models/emotion_mobilenetv3.onnx (hoặc khi bật thủ công trên giao diện), hệ thống chạy ở Demo Mode để kiểm tra giao diện và luồng xử lý.

Kết quả tham khảo
Test Accuracy: ~60-75% (tùy số epoch và hyperparameter)

FPS realtime: ~25-35 FPS (trên CPU)

Inference time: ~15-25ms per frame

Cấu trúc project
Plaintext
Realtime_FER_System/
+-- train.py                 # Script huấn luyện model & xuất ONNX
+-- app.py                   # Giao diện Streamlit & inference realtime
+-- requirements.txt         # Danh sách thư viện phụ thuộc
+-- README.md                # Tài liệu hướng dẫn
+-- .gitignore               # Cấu hình loại trừ file/thư mục khi đẩy Git
+-- data/                    # Dataset FER2013 (không push lên GitHub)
|   +-- train/
|   +-- test/
+-- models/                  # Chứa model đã xuất
    +-- emotion_mobilenetv3.onnx
Xử lý sự cố thường gặp
Lỗi: "Không thể mở webcam"
Kiểm tra lại Camera ID trong sidebar (mặc định: 0)

Thử đổi sang 1, 2, ... nếu máy có nhiều camera hoặc ứng dụng khác đang chiếm webcam

Lỗi: "Chưa tìm thấy file .onnx"
Chạy py -3.11 train.py để tạo models/emotion_mobilenetv3.onnx

Hoặc bật Demo Mode để chạy thử giao diện

Lỗi thiếu thư viện khi export ONNX (onnxscript / onnx)
Cài bổ sung bằng lệnh:

Bash
py -3.11 -m pip install onnxscript onnx
Lỗi: Không tìm thấy dataset khi train
Kiểm tra lại cấu trúc thư mục data/train/ và data/test/

Đảm bảo đủ 7 thư mục lớp cảm xúc (angry, disgust, fear, happy, neutral, sad, surprise)

Ghi chú
Dataset: FER2013 có ~28,700 ảnh train và ~3,589-7,178 ảnh test (kích thước gốc 48x48 grayscale)

Tiền xử lý: Ảnh khuôn mặt được resize về 224x224 RGB và chuẩn hóa trước khi đưa vào MobileNetV3 Small

Định dạng xuất: ONNX giúp suy luận nhanh và tương thích tốt với onnxruntime

Tài liệu tham khảo
FER2013 Dataset: https://www.kaggle.com/datasets/msambare/fer2013

MediaPipe Face Detection: https://mediapipe.dev/

MobileNetV3: https://pytorch.org/vision/stable/models/mobilenetv3.html

ONNX Runtime: https://onnxruntime.ai/

Liên hệ
GitHub: https://github.com/ducluvnemo/Realtime_FER_System

License
MIT License - Tự do sử dụng cho mục đích học tập và nghiên cứu.


---

### Mẹo ghi file đúng chuẩn UTF-8 từ PowerShell (đỡ bị lỗi font lần sau)
Nếu bạn muốn tự tạo/ghi lại file bằng PowerShell mà không bị lỗi dấu tiếng Việt, luôn dùng `-Encoding utf8` (ví dụ `Out-File -FilePath README.md -Encoding utf8`) và mở file bằng Notepad / Visual Studio kiểm tra lại tiếng Việt trước khi `git add` và `git push`.

Sau khi lưu file `README.md` xong, bạn chỉ cần chạy `git add README.md`, `git commit -m "Fix README
