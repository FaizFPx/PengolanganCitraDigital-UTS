import streamlit as st
import cv2
import numpy as np
from model import FingerMathModel

st.set_page_config(page_title="Latihan Matematika dengan Jari", layout="wide")
st.title("Penjumlahan Interaktif dengan Jari")

st.markdown("""
🎥 **Kamera 1:** Pra-pemrosesan (Grayscale + Threshold)  
🎥 **Kamera 2:** Deteksi Jari & Evaluasi Soal  
""")

# Inisialisasi model
if "model" not in st.session_state:
    st.session_state.model = FingerMathModel()

start = st.button("▶️ Mulai Kamera")
stop = st.button("⏹️ Berhenti Kamera")

if "run" not in st.session_state:
    st.session_state.run = False

if start:
    st.session_state.run = True
if stop:
    st.session_state.run = False

# Layout Streamlit
st.subheader("📷 Kamera Pra-pemrosesan")
preprocess_window = st.image(np.zeros((240, 320), dtype=np.uint8),
                             caption="Pra-pemrosesan", use_container_width=True)

st.subheader("🖐️ Kamera Deteksi Jari & Evaluasi")
detect_window = st.image(np.zeros((480, 640, 3), dtype=np.uint8),
                         caption="Deteksi Jari", use_container_width=True)

if st.session_state.run:
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    st.info("Kamera aktif. Arahkan tangan ke kamera.")

    while st.session_state.run:
        ret, frame = cap.read()
        if not ret:
            st.warning("Kamera tidak terdeteksi.")
            break

        processed, combined = st.session_state.model.process_frame(frame)

        preprocess_window.image(combined, channels="GRAY", use_container_width=True)
        detect_window.image(cv2.cvtColor(processed, cv2.COLOR_BGR2RGB), use_container_width=True)

    cap.release()
else:
    st.info("Tekan ▶️ untuk mulai kamera.")
