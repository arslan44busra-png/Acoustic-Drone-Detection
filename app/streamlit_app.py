"""Public Streamlit demo for the experimental DroneNet classifier."""

from __future__ import annotations

import json
import sys
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from drone_detection.features import FeatureConfig, extract_features
from drone_detection.inference import DroneInference
from drone_detection.preprocessing import load_audio

WEIGHTS_PATH = ROOT / "results/training/dads/full/dronenet_best.pt"
NORMALIZER_PATH = ROOT / "app/assets/training_normalization.json"
METRICS_PATH = ROOT / "app/assets/test_metrics.json"

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_AUDIO_SECONDS = 60

st.set_page_config(
    page_title="Akustik Drone Tespiti",
    page_icon="🎧",
    layout="wide"
)

st.title("🎧 Akustik Drone Tespiti")

st.write(
    "Kısa bir ses kaydı yükleyin. "
    "Model sesi yarım saniyelik pencerelerle analiz eder."
)

st.warning(
    "Bu, araştırma amaçlı deneysel bir sınıflandırma modelidir. "
    "Sonuçlar güvenlik açısından kritik kararlarda kullanılmamalıdır."
)

with st.sidebar:
    st.header("Model bilgisi")
    st.markdown("**DroneNet · Log-Mel · CPU**")
    st.caption(
        "Eğitilmiş ağırlıklar ve eğitim normalizasyonu "
        "proje dosyalarından yüklenir."
    )
    st.caption("DADS ayrılmış test kümesi: 1.500 ses")

if not all(
    path.is_file()
    for path in (WEIGHTS_PATH, NORMALIZER_PATH, METRICS_PATH)
):
    st.error(
        "Demo için gerekli model, normalizasyon veya "
        "metrik dosyası bulunamadı."
    )
    st.stop()

config = FeatureConfig(feature_type="log_mel")


@st.cache_resource(show_spinner="Eğitilmiş model yükleniyor…")
def load_predictor() -> DroneInference:
    return DroneInference(
        WEIGHTS_PATH,
        NORMALIZER_PATH,
        config,
        device="cpu"
    )


try:
    predictor = load_predictor()
except (OSError, ValueError, RuntimeError) as exc:
    st.error(f"Model yüklenemedi: {exc}")
    st.stop()

upload = st.file_uploader(
    "Ses dosyanızı yükleyin",
    type=["wav", "flac", "ogg", "aiff", "aif"],
    help="En fazla 25 MB ve 60 saniye. WAV, FLAC, OGG veya AIFF.",
    max_upload_size=25,
)

if upload is None:
    st.info(
        "Analiz için kendi ses dosyanızı yükleyin. "
        "Hazır örnek sesler yayın lisansları "
        "doğrulanmadığı için sunulmuyor."
    )

else:
    source = upload.getvalue()

    if len(source) > MAX_UPLOAD_BYTES:
        st.error("Dosya boyutu 25 MB sınırını aşıyor.")
        st.stop()

    try:
        info = sf.info(io.BytesIO(source))
        duration = info.frames / info.samplerate

        if duration <= 0 or duration > MAX_AUDIO_SECONDS:
            st.error("Ses süresi 0 ile 60 saniye arasında olmalıdır.")
            st.stop()

        audio = load_audio(
            source,
            target_sample_rate=config.sample_rate
        )

    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        st.error(f"Ses dosyası okunamadı: {exc}")
        st.stop()

    playable = io.BytesIO()
    sf.write(playable, audio.waveform.cpu().numpy(), audio.sample_rate,
             format="WAV", subtype="PCM_16")
    st.audio(playable.getvalue(), format="audio/wav")

    st.caption(
        f"Seçili kayıt: **{upload.name}** · "
        f"{duration:.1f} saniye"
    )

    left, right = st.columns(2)

    with left:
        st.subheader("Dalga biçimi")

        fig, ax = plt.subplots(figsize=(8, 2.6))

        times = (
            np.arange(audio.waveform.numel())
            / audio.sample_rate
        )

        ax.plot(
            times,
            audio.waveform.numpy(),
            color="#168e9a",
            linewidth=0.7
        )

        ax.set(xlabel="Zaman (s)", ylabel="Genlik")

        st.pyplot(fig, clear_figure=True)
        plt.close(fig)

    with right:
        st.subheader("Log-Mel gösterimi (ilk 0,5 sn)")

        segment_samples = round(0.5 * audio.sample_rate)
        segment = audio.waveform[:segment_samples]

        if segment.numel() < segment_samples:
            segment = torch.nn.functional.pad(
                segment,
                (0, segment_samples - segment.numel())
            )

        fig, ax = plt.subplots(figsize=(8, 2.6))

        ax.imshow(
            extract_features(segment, config).numpy(),
            origin="lower",
            aspect="auto",
            cmap="magma"
        )

        ax.set(
            xlabel="Zaman çerçevesi",
            ylabel="Mel bandı"
        )

        st.pyplot(fig, clear_figure=True)
        plt.close(fig)

    if st.button("Kaydı analiz et", type="primary"):
        with st.spinner("Ses segmentleri analiz ediliyor..."):
            try:
                result = predictor.predict(source)
            except (OSError, RuntimeError, ValueError) as exc:
                st.error(f"Ses analiz edilemedi: {exc}")
                st.stop()

        is_drone = result["file_prediction"] == "Drone"

        st.subheader("Analiz sonucu")

        if is_drone:
            st.error("🚁 DRONE TESPİT EDİLDİ")
        else:
            st.success("✓ DRONE TESPİT EDİLMEDİ")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Sınıflandırma",
            "Drone" if is_drone else "Drone değil"
        )

        c2.metric(
            "Ortalama drone skoru",
            f"%{result['drone_probability'] * 100:.1f}"
        )

        c3.metric(
            "Tahmin süresi",
            f"{result['inference_seconds']:.3f} sn"
        )

        st.caption(
            f"{result['segment_count']} segment · "
            f"Eşik: %{result['threshold'] * 100:.0f}"
        )

        st.caption(
            f"En yüksek segment skoru: %{result['maximum_segment_probability'] * 100:.1f} · "
            f"Pozitif segment: {result['positive_segment_count']}/{result['segment_count']}. "
        )
        st.write(
            f"En uzun pozitif seri: **{result['longest_run']}** segment. "
            f"Drone kararı için gereken: **{result['required_run']}**."
        )
        st.caption(
            "Skoru eşiğe ulaşan segment pozitiftir. Tek segmentli kayıtlarda bir, "
            "diğerlerinde art arda en az iki pozitif segment gerekir. "
            "Son pencere öncekiyle kısmen örtüşebilir."
        )
        with st.expander("Segment ayrıntıları"):
            st.dataframe(
                result["segments"],
                use_container_width=True,
                hide_index=True
            )

    st.caption(
        "Yüklenen ses bu demo tarafından kalıcı olarak saklanmaz; "
        "analiz oturumu sırasında bellekte işlenir."
    )

st.divider()
st.header("Model performansı")

try:
    metrics = json.loads(
        METRICS_PATH.read_text(encoding="utf-8")
    )

    st.caption("Bu ölçümler DADS testindeki 1.500 yarım saniyelik örneğe aittir. Uzun kayıtların dosya düzeyindeki başarısı ayrıca değerlendirilmelidir.")

    cols = st.columns(5)

    for col, label, key in zip(
        cols,
        ["Doğruluk", "Kesinlik", "Duyarlılık", "F1 skoru", "ROC-AUC"],
        ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    ):
        col.metric(label, f"%{metrics[key] * 100:.2f}")

    details = st.columns(4)

    for col, label, key in zip(
        details,
        [
            "Doğru negatif",
            "Yanlış pozitif",
            "Yanlış negatif",
            "Doğru pozitif"
        ],
        [
            "true_negative",
            "false_positive",
            "false_negative",
            "true_positive"
        ]
    ):
        col.metric(label, f"{metrics[key]:,}")

    st.caption(
        f"Test örneği: {metrics['sample_count']:,} · "
        f"Özgüllük: %{metrics['specificity'] * 100:.2f} · "
        f"PR-AUC: %{metrics['pr_auc'] * 100:.2f} · "
        f"CPU gecikmesi: "
        f"{metrics['cpu_inference_latency']['mean_ms']:.2f} ms"
    )

except (OSError, ValueError, KeyError) as exc:
    st.error(f"Test metrikleri okunamadı: {exc}")