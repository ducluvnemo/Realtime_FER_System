# Realtime Facial Emotion Recognition System (FER2013)

H? th?ng nh?n di?n c?m x?c khu?n m?t realtime s? d?ng **FER2013 dataset**, **MobileNetV3** v? **ONNX** model format.

## ?? T?nh n?ng

- ? Nh?n di?n **7 c?m x?c** (Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise)
- ? X? l? realtime t? webcam
- ? Demo Mode ?? ch?y th? giao di?n
- ? H? tr? upload ?nh t?nh ?? ki?m tra
- ? Hi?n th? x?c su?t ph?n b? c?m x?c
- ? Model ONNX nh?, ch?y nhanh tr?n CPU

## ?? Y?u c?u

- Python 3.11+
- Webcam (?? ch?y realtime)
- Dataset FER2013 (t?i t? Kaggle ho?c Hugging Face)

## ?? H??ng d?n c?i ??t

### 1. Clone repository
```bash
git clone https://github.com/ducluvnemo/Realtime_FER_System.git
cd Realtime_FER_System
```

### 2. C?i ??t dependencies
```bash
pip install -r requirements.txt
```

### 3. T?i dataset FER2013

**Option A: T? Kaggle** (Khuy?n d?ng - ?? chia s?n train/test)
1. T?i t?: https://www.kaggle.com/datasets/msambare/fer2013
2. Gi?i n?n v? s?p x?p c?u tr?c:
```
Realtime_FER_System/
Ñ•ÑüÑü data/
Ñ†   Ñ•ÑüÑü train/
Ñ†   Ñ†   Ñ•ÑüÑü angry/
Ñ†   Ñ†   Ñ•ÑüÑü disgust/
Ñ†   Ñ†   Ñ•ÑüÑü fear/
Ñ†   Ñ†   Ñ•ÑüÑü happy/
Ñ†   Ñ†   Ñ•ÑüÑü neutral/
Ñ†   Ñ†   Ñ•ÑüÑü sad/
Ñ†   Ñ†   Ñ§ÑüÑü surprise/
Ñ†   Ñ§ÑüÑü test/
Ñ†       Ñ•ÑüÑü angry/
Ñ†       Ñ•ÑüÑü disgust/
Ñ†       Ñ•ÑüÑü fear/
Ñ†       Ñ•ÑüÑü happy/
Ñ†       Ñ•ÑüÑü neutral/
Ñ†       Ñ•ÑüÑü sad/
Ñ†       Ñ§ÑüÑü surprise/
Ñ•ÑüÑü train.py
Ñ•ÑüÑü app.py
Ñ§ÑüÑü models/
```

**Option B: T? Hugging Face**
```bash
# T?i fer2013-cleaned t?: https://huggingface.co/datasets/ashraq/fer2013-cleaned
# R?i extract v?o th? m?c data/
```

### 4. Hu?n luy?n model

Ch?y script hu?n luy?n (ch?y li?n t?c, t? ??ng recover n?u g?p l?i):
```bash
py -3.11 train.py
```

**Th?ng s? hu?n luy?n:**
- **Epochs**: 6
- **Batch Size**: 64
- **Learning Rate**: 1e-3
- **Model**: MobileNetV3 Small
- **Input Size**: 224Å~224 RGB
- **Output**: ONNX format

Khi ho?n t?t, file model s? ???c l?u t?i: `models/emotion_mobilenetv3.onnx`

### 5. Ch?y ?ng d?ng Streamlit

```bash
py -3.11 -m streamlit run app.py
```

M? browser t?i: **http://localhost:8501**

## ?? C?ch s? d?ng

### Ch? ?? Realtime Webcam
1. B?m **? B?t Camera**
2. H? th?ng s? ph?t hi?n khu?n m?t v? d? ?o?n c?m x?c
3. B?m **? D?ng Camera** ?? d?ng

### Ch? ?? Test ?nh t?nh
1. Ch?n tab **??? Test ?nh t?nh**
2. Upload ?nh JPG/PNG
3. H? th?ng s? ph?n t?ch v? hi?n th? k?t qu?

### Demo Mode
- N?u ch?a c? file `models/emotion_mobilenetv3.onnx`, h? th?ng s? ch?y **Demo Mode**
- D?ng ?? test giao di?n m? kh?ng c?n model th?c

## ?? K?t qu? d? ki?n

- **Test Accuracy**: 60-75% (t?y v?o hyperparameter)
- **FPS realtime**: 25-35 FPS (tr?n CPU)
- **Inference time**: 15-25ms per frame

## ?? C?u tr?c project

```
Realtime_FER_System/
Ñ•ÑüÑü train.py              # Script hu?n luy?n model
Ñ•ÑüÑü app.py                # Giao di?n Streamlit
Ñ•ÑüÑü requirements.txt      # Dependencies
Ñ•ÑüÑü README.md             # H??ng d?n n?y
Ñ•ÑüÑü .gitignore           # Git ignore file
Ñ•ÑüÑü data/                # Dataset (kh?ng ???c push l?n Git)
Ñ†   Ñ•ÑüÑü train/
Ñ†   Ñ§ÑüÑü test/
Ñ§ÑüÑü models/              # Model files (kh?ng ???c push l?n Git)
    Ñ§ÑüÑü emotion_mobilenetv3.onnx
```

## ?? Troubleshooting

### L?i: "Kh?ng th? m? webcam"
- Ki?m tra Camera ID trong sidebar (m?c ??nh: 0)
- Th? thay ??i th?nh 1, 2, ... n?u c? nhi?u camera

### L?i: "Ch?a t?m th?y file .onnx"
- Ch?y `train.py` ?? hu?n luy?n model
- Ho?c b?t **Demo Mode** ?? ch?y th?

### L?i: "CUDA out of memory"
- Script s? t? ??ng recover
- N?u v?n l?i, gi?m `BATCH_SIZE` trong `train.py` xu?ng 32 ho?c 16

### L?i: Dataset kh?ng t?m th?y
- Ki?m tra c?u tr?c th? m?c `data/train/` v? `data/test/`
- ??m b?o c?c th? m?c c?m x?c c? ch? th??ng: angry, disgust, fear, happy, neutral, sad, surprise

## ?? Ghi ch?

- **Dataset**: FER2013 c? ~28,700 ?nh train v? ~3,589-7,178 ?nh test (48Å~48 grayscale)
- **Model**: MobileNetV3 Small ???c resize th?nh 224Å~224 RGB
- **Format xu?t**: ONNX ?? c? t?nh t??ng th?ch cao
- **Ch?y li?n t?c**: Script `train.py` s? t? ??ng kh?i ??ng l?i n?u g?p l?i

## ?? Tham kh?o

- FER2013 Dataset: https://www.kaggle.com/datasets/msambare/fer2013
- MediaPipe Face Detection: https://mediapipe.dev/
- MobileNetV3: https://pytorch.org/vision/stable/models/mobilenetv3.html
- ONNX Runtime: https://onnxruntime.ai/

## ?? Li?n h?

GitHub: https://github.com/ducluvnemo/Realtime_FER_System

## ?? License

MIT License - T? do s? d?ng cho m?c ??ch h?c t?p v? th??ng m?i

---

**Happy Emotion Recognition! ??**
