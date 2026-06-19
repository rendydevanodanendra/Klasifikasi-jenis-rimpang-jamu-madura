import streamlit as st
import numpy as np
import json
import os
from PIL import Image

# ============================================================
# KONFIGURASI HALAMAN
# ============================================================
st.set_page_config(
    page_title="Klasifikasi Rimpang Jamu Madura",
    page_icon="🌿",
    layout="centered"
)

# ============================================================
# LOAD MODEL & KELAS — hanya sekali, di-cache ke session
# ============================================================
@st.cache_resource
def load_model_and_classes():
    """
    Muat model .keras dan daftar kelas.
    Cache supaya tidak reload setiap ada interaksi.
    """
    import tensorflow as tf  # import di dalam fungsi agar startup lebih cepat

    # Path model relatif terhadap file app.py
    MODEL_PATH  = os.path.join(os.path.dirname(__file__), "rimpang_model.keras")
    CLASSES_PATH = os.path.join(os.path.dirname(__file__), "classes.json")

    if not os.path.exists(MODEL_PATH):
        st.error(
            "❌ File model **rimpang_model.keras** tidak ditemukan!\n\n"
            "Pastikan kamu sudah meng-upload file model ke repository GitHub "
            "dan path-nya sudah benar."
        )
        st.stop()

    if not os.path.exists(CLASSES_PATH):
        st.error(
            "❌ File **classes.json** tidak ditemukan!\n\n"
            "Pastikan file classes.json ada di repository GitHub bersama app.py."
        )
        st.stop()

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(CLASSES_PATH, "r") as f:
        class_names = json.load(f)

    return model, class_names


def preprocess_image(image: Image.Image) -> np.ndarray:
    """
    Resize ke 224x224, konversi ke array, tambah dimensi batch.
    TIDAK perlu preprocess_input manual karena EfficientNetB0
    sudah include preprocessing layer di dalam arsitektur model kita.
    """
    image = image.convert("RGB")
    image = image.resize((224, 224))
    img_array = np.array(image, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)  # shape: (1, 224, 224, 3)
    return img_array


def predict(model, img_array: np.ndarray, class_names: list):
    """Jalankan prediksi dan kembalikan label + confidence semua kelas."""
    probs = model.predict(img_array, verbose=0)[0]  # shape: (NUM_CLASSES,)
    top_idx = int(np.argmax(probs))
    return top_idx, probs


# ============================================================
# UI — HEADER
# ============================================================
st.title("🌿 Klasifikasi Rimpang Jamu Madura")
st.markdown(
    """
    Aplikasi ini menggunakan model **Transfer Learning EfficientNetB0** 
    untuk mengidentifikasi jenis rimpang jamu Madura dari foto irisan (slice).

    **Kelas yang dapat dikenali:** Jahe · Kencur · Kunyit · Lengkuas · Temulawak
    """
)

st.divider()

# ============================================================
# LOAD MODEL (dengan spinner agar user tahu sedang loading)
# ============================================================
with st.spinner("⏳ Memuat model, harap tunggu sebentar..."):
    model, class_names = load_model_and_classes()

st.success(f"✅ Model siap! Dapat mengenali **{len(class_names)}** kelas rimpang.")

# ============================================================
# UPLOAD GAMBAR
# ============================================================
st.subheader("📸 Upload Foto Irisan Rimpang")
uploaded_file = st.file_uploader(
    "Pilih file gambar (JPG, JPEG, PNG)",
    type=["jpg", "jpeg", "png"],
    help="Pastikan foto menampilkan irisan rimpang dengan jelas dan background bersih."
)

if uploaded_file is not None:
    # Tampilkan gambar yang diupload
    image = Image.open(uploaded_file)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(image, caption="Gambar yang diupload", use_container_width=True)

    with col2:
        with st.spinner("🔍 Sedang menganalisis..."):
            img_array = preprocess_image(image)
            top_idx, probs = predict(model, img_array, class_names)

        top_label      = class_names[top_idx]
        top_confidence = probs[top_idx] * 100

        # Badge warna berdasarkan confidence
        if top_confidence >= 80:
            badge = "🟢"
            color = "green"
        elif top_confidence >= 60:
            badge = "🟡"
            color = "orange"
        else:
            badge = "🔴"
            color = "red"

        st.markdown(f"### {badge} Hasil Prediksi")
        st.markdown(
            f"<h2 style='color:{color}; margin-top:0'>{top_label}</h2>",
            unsafe_allow_html=True
        )
        st.metric(label="Confidence", value=f"{top_confidence:.2f}%")

        st.divider()
        st.markdown("**Probabilitas semua kelas:**")
        for i, (cls, prob) in enumerate(zip(class_names, probs)):
            bar_pct = float(prob)
            st.progress(bar_pct, text=f"{cls}: {prob*100:.1f}%")

# ============================================================
# FOOTER
# ============================================================
st.divider()
st.markdown(
    "<small>Dibuat dengan ❤️ menggunakan TensorFlow & Streamlit · "
    "Model: EfficientNetB0 Transfer Learning</small>",
    unsafe_allow_html=True
)
