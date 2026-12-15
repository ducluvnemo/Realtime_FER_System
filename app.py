import time
import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Facial Emotion Recognition (Realtime)",
    page_icon="😊",
    layout="wide",
)

EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
EMOTION_VI = {
    "Angry": "Tức giận",
    "Disgust": "Ghê tởm",
    "Fear": "Sợ hãi",
    "Happy": "Vui vẻ",
    "Sad": "Buồn bã",
    "Surprise": "Ngạc nhiên",
    "Neutral": "Bình thường",
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def softmax(x: np.ndarray) -> np.ndarray:
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / np.sum(e_x, axis=1, keepdims=True)


def preprocess_face(face_bgr: np.ndarray, size: int = 224) -> np.ndarray:
    img = cv2.resize(face_bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    img = np.transpose(img, (2, 0, 1))
    return np.expand_dims(img, axis=0)


@st.cache_resource
def init_detector(min_conf: float):
    return mp.solutions.face_detection.FaceDetection(
        model_selection=0, min_detection_confidence=min_conf
    )


@st.cache_resource
def init_ort_session(model_path: str):
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    return session, input_name


def predict_emotion(face_bgr: np.ndarray, session, input_name: str, demo_mode: bool):
    t0 = time.perf_counter()
    if demo_mode or session is None:
        # Chế độ chạy thử giao diện khi chưa có file model .onnx
        time.sleep(0.008)
        rng = np.random.default_rng()
        logits = rng.normal(loc=0.0, scale=1.2, size=(1, len(EMOTIONS))).astype(np.float32)
    else:
        inp = preprocess_face(face_bgr, size=224)
        logits = session.run(None, {input_name: inp})[0]

    inference_ms = (time.perf_counter() - t0) * 1000.0
    probs = softmax(logits)[0]
    return probs, inference_ms


def process_frame(frame_bgr: np.ndarray, detector, session, input_name: str, demo_mode: bool):
    h, w, _ = frame_bgr.shape
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    det_res = detector.process(rgb)

    total_inf_ms = 0.0
    probs_out = np.zeros(len(EMOTIONS), dtype=np.float32)
    detected_summary = None

    if det_res.detections:
        for idx_det, det in enumerate(det_res.detections):
            bbox = det.location_data.relative_bounding_box
            x1 = max(0, int(bbox.xmin * w))
            y1 = max(0, int(bbox.ymin * h))
            x2 = min(w, int((bbox.xmin + bbox.width) * w))
            y2 = min(h, int((bbox.ymin + bbox.height) * h))

            # Nới nhẹ vùng crop quanh mặt để giữ ngữ cảnh biểu cảm
            pad_x = int(0.08 * (x2 - x1))
            pad_y = int(0.08 * (y2 - y1))
            cx1 = max(0, x1 - pad_x)
            cy1 = max(0, y1 - pad_y)
            cx2 = min(w, x2 + pad_x)
            cy2 = min(h, y2 + pad_y)

            face_crop = frame_bgr[cy1:cy2, cx1:cx2]
            if face_crop.size == 0:
                continue

            probs, inf_ms = predict_emotion(face_crop, session, input_name, demo_mode)
            total_inf_ms += inf_ms

            best_idx = int(np.argmax(probs))
            emo_en = EMOTIONS[best_idx]
            emo_vi = EMOTION_VI[emo_en]
            conf_pct = float(probs[best_idx] * 100.0)

            if idx_det == 0:
                probs_out = probs
                detected_summary = (emo_vi, emo_en, conf_pct)

            color = (0, 220, 90) if conf_pct >= 50 else (0, 180, 255)
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, 2)

            label_text = f"{emo_en} ({conf_pct:.1f}%)"
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            top_y = max(25, y1 - 8)
            cv2.rectangle(
                frame_bgr, (x1, top_y - th - 6), (x1 + tw + 8, top_y + 4), color, -1
            )
            cv2.putText(
                frame_bgr,
                label_text,
                (x1 + 4, top_y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (15, 15, 15),
                2,
            )

    return frame_bgr, probs_out, total_inf_ms, detected_summary


# --- GIAO DIỆN CHÍNH ---
st.markdown(
    """
    <div style="padding:12px 18px;border-radius:10px;background:linear-gradient(90deg,#16222A,#3A6073);color:white;margin-bottom:14px;">
        <h2 style="margin:0;color:white;">NHẬN DIỆN CẢM XÚC KHUÔN MẶT REALTIME</h2>
        <p style="margin:4px 0 0 0;opacity:0.9;">Pipeline: MediaPipe Face Detection + MobileNetV3 (ONNX) + OpenCV</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Cấu hình hệ thống")
    model_path = st.text_input("Đường dẫn model (.onnx)", "models/emotion_mobilenetv3.onnx")
    cam_id = st.number_input("Camera ID", min_value=0, max_value=5, value=0, step=1)
    min_conf = st.slider("Ngưỡng phát hiện mặt (MediaPipe)", 0.2, 0.9, 0.55, 0.05)
    frame_w = st.selectbox("Độ phân giải camera", [640, 800, 1280], index=0)

    session, input_name = None, None
    model_loaded = False
    try:
        session, input_name = init_ort_session(model_path)
        model_loaded = True
        st.success("Đã tải model ONNX thành công.")
    except Exception:
        st.warning("Chưa tìm thấy file .onnx — đang bật Demo Mode để chạy thử.")

    demo_mode = st.checkbox("Demo Mode (chạy thử khi chưa có model)", value=not model_loaded)

detector = init_detector(min_conf)

tab_rt, tab_img = st.tabs(["🎥 Realtime Webcam", "🖼️ Test Ảnh tĩnh"])

with tab_rt:
    c_btn1, c_btn2, _ = st.columns([1, 1, 4])
    if "cam_running" not in st.session_state:
        st.session_state.cam_running = False

    if c_btn1.button("▶ Bật Camera", type="primary", use_container_width=True):
        st.session_state.cam_running = True
    if c_btn2.button("⏹ Dừng Camera", use_container_width=True):
        st.session_state.cam_running = False

    col_vid, col_info = st.columns([1.85, 1])
    vid_box = col_vid.empty()

    with col_info:
        m1, m2 = st.columns(2)
        fps_card = m1.empty()
        inf_card = m2.empty()
        emo_card = st.empty()
        st.caption("Xác suất phân bố 7 cảm xúc")
        chart_card = st.empty()

    if st.session_state.cam_running:
        cap = cv2.VideoCapture(int(cam_id))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(frame_w))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(frame_w * 3 / 4))

        prev_t = time.perf_counter()
        fps_smooth = 0.0

        while st.session_state.cam_running and cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                st.error("Không thể đọc dữ liệu từ webcam.")
                st.session_state.cam_running = False
                break

            frame = cv2.flip(frame, 1)
            annotated, probs, inf_ms, summary = process_frame(
                frame, detector, session, input_name, demo_mode
            )

            now = time.perf_counter()
            dt = now - prev_t
            prev_t = now
            inst_fps = (1.0 / dt) if dt > 0 else 0.0
            fps_smooth = inst_fps if fps_smooth == 0 else (0.85 * fps_smooth + 0.15 * inst_fps)

            vid_box.image(
                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                channels="RGB",
                use_container_width=True,
            )

            fps_color = "normal" if fps_smooth >= 30 else "off"
            fps_card.metric("FPS", f"{fps_smooth:.1f}", delta="Mục tiêu ≥ 30", delta_color=fps_color)
            inf_card.metric("Inference Time", f"{inf_ms:.1f} ms", delta="Mục tiêu ≤ 25ms", delta_color="inverse")

            if summary:
                emo_vi, emo_en, conf_pct = summary
                emo_card.info(f"**Cảm xúc:** {emo_vi} (*{emo_en}*) — **{conf_pct:.1f}%**")
            else:
                emo_card.warning("Không phát hiện khuôn mặt trong khung hình.")

            chart_dict = {f"{EMOTION_VI[e]} ({e})": round(float(probs[i]) * 100, 1) for i, e in enumerate(EMOTIONS)}
            chart_card.bar_chart(chart_dict, height=260)

        cap.release()
    else:
        vid_box.info("Nhấn **▶ Bật Camera** để bắt đầu nhận diện cảm xúc thời gian thực.")

with tab_img:
    uploaded = st.file_uploader("Tải lên ảnh khuôn mặt (JPG, PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        pil_img = Image.open(uploaded).convert("RGB")
        bgr_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        annotated, probs, inf_ms, summary = process_frame(
            bgr_img, detector, session, input_name, demo_mode
        )
        c1, c2 = st.columns([1.6, 1])
        c1.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
        with c2:
            st.metric("Inference Time", f"{inf_ms:.1f} ms")
            if summary:
                emo_vi, emo_en, conf_pct = summary
                st.success(f"**Kết quả:** {emo_vi} (*{emo_en}*) — **{conf_pct:.1f}%**")
            else:
                st.warning("Không tìm thấy khuôn mặt trên ảnh.")
            chart_dict = {f"{EMOTION_VI[e]} ({e})": round(float(probs[i]) * 100, 1) for i, e in enumerate(EMOTIONS)}
            st.bar_chart(chart_dict)