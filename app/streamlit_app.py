"""Akustik drone alg?lama i?in T?rk?e Streamlit demosu."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone_detection.features import FeatureConfig, extract_features
from drone_detection.inference import DroneInference
from drone_detection.preprocessing import load_audio
from drone_detection.model import count_parameters

st.set_page_config(page_title="Akustik Drone Alg?lama", page_icon="??", layout="wide")
st.markdown("""<style>
.main {background:linear-gradient(145deg,#f5f8fc 0%,#eef3fa 100%)}
[data-testid=stMetric] {background:white;padding:18px;border:1px solid #e5eaf1;border-radius:14px}
.hero {padding:1.5rem 1.8rem;border-radius:18px;background:linear-gradient(120deg,#12243a,#234d68);color:#fff;margin-bottom:1rem}
</style>""", unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>?? Akustik Drone Alg?lama</h1><p>Ses kayd?n? y?kleyin; model segmentleri analiz ederek tahminini g?stersin.</p></div>', unsafe_allow_html=True)

with st.sidebar:
    st.header("Model ayarlar?")
    default_root = ROOT / "checkpoints"
    weights_text = st.text_input("A??rl?k dosyas?", str(default_root / "dronenet_best.pt"))
    normalizer_text = st.text_input("Normalizasyon dosyas?", str(default_root / "normalization.json"))
    feature_type = st.selectbox("?zellik t?r?", ["log_mel", "stft_power"], format_func=lambda x: "Log-Mel" if x == "log_mel" else "STFT g??")
    st.caption("E?itimde kullan?lan ?zellik t?r? ve e?le?en normalizasyon dosyas?n? se?in.")

weights_path, normalizer_path = Path(weights_text), Path(normalizer_text)
if not weights_path.is_file() or not normalizer_path.is_file():
    st.warning("Model dosyalar? hen?z haz?r de?il. A??rl?k dosyas? ve e?le?en normalizasyon dosyas? bulununca yollar? soldan se?in. Model e?itimi tamamlanmadan tahmin g?sterilmez.")
    st.info("Colab e?itimi tamamland?ktan sonra en iyi a??rl?klar? ve normalizasyon JSON dosyas?n? bu bilgisayara kopyalay?n.")
    st.stop()

config = FeatureConfig(feature_type=feature_type)
try:
    predictor = DroneInference(weights_path, normalizer_path, config, device="cpu")
except (OSError, ValueError, RuntimeError) as exc:
    st.error(f"Model y?klenemedi: {exc}")
    st.stop()

st.caption(f"Ayg?t: CPU ? Parametre: {count_parameters(predictor.model):,} ? A??rl?k dosyas?: {weights_path.stat().st_size / (1024 * 1024):.2f} MB ? ?zellik: {'Log-Mel' if feature_type == 'log_mel' else 'STFT g??'}")
upload = st.file_uploader("Ses dosyas? y?kleyin", type=["wav", "flac", "ogg", "aiff", "aif"])
if upload is not None:
    st.audio(upload.getvalue())
    try:
        audio = load_audio(upload.getvalue(), target_sample_rate=config.sample_rate)
        left, right = st.columns(2)
        with left:
            st.subheader("Dalga bi?imi")
            fig, ax = plt.subplots(figsize=(8, 2.5))
            times = np.arange(audio.waveform.numel()) / audio.sample_rate
            ax.plot(times, audio.waveform.numpy(), color="#147d92", linewidth=0.7)
            ax.set(xlabel="Zaman (s)", ylabel="Genlik")
            ax.grid(alpha=0.2)
            st.pyplot(fig, clear_figure=True)
            plt.close(fig)
        with right:
            st.subheader("Log-Mel spektrogram?")
            mel_cfg = FeatureConfig(feature_type="log_mel", sample_rate=config.sample_rate, n_fft=config.n_fft, hop_length=config.hop_length, n_mels=config.n_mels, center=config.center)
            segment = audio.waveform[:round(0.5 * audio.sample_rate)]
            if segment.numel() < round(0.5 * audio.sample_rate):
                segment = __import__("torch").nn.functional.pad(segment, (0, round(0.5 * audio.sample_rate) - segment.numel()))
            mel = extract_features(segment, mel_cfg).numpy()
            fig, ax = plt.subplots(figsize=(8, 2.5))
            ax.imshow(mel, origin="lower", aspect="auto", cmap="magma")
            ax.set(xlabel="Zaman ?er?evesi", ylabel="Mel band?")
            st.pyplot(fig, clear_figure=True)
            plt.close(fig)
        if st.button("Kayd? analiz et", type="primary", use_container_width=True):
            with st.spinner("Ses segmentleri CPU ?zerinde analiz ediliyor..."):
                result = predictor.predict(upload.getvalue())
            is_drone = result["file_prediction"] == "Drone"
            st.success("Drone sesi tespit edildi" if is_drone else "Drone sesi tespit edilmedi")
            c1, c2, c3 = st.columns(3)
            c1.metric("S?n?fland?rma", result["file_prediction"])
            c2.metric("Drone tahmin skoru", f"%{result['drone_probability'] * 100:.1f}")
            c3.metric("Tahmin s?resi", f"{result['inference_seconds']:.3f} sn")
            st.subheader("Segment tahminleri")
            st.dataframe(result["segments"], use_container_width=True, hide_index=True)
    except (OSError, ValueError, RuntimeError) as exc:
        st.error(f"Ses ??z?mlenemedi veya analiz edilemedi: {exc}")
