import os
import subprocess
import tempfile
import time
import numpy as np
import sherpa_onnx
import soundfile as sf
import streamlit as st
from huggingface_hub import snapshot_download

st.set_page_config(
    page_title="Beo TDT - Real-Time Meeting Transcriber",
    page_icon="🎙️",
    layout="wide",
)


@st.cache_resource(show_spinner="Mengunduh & memuat model Beo TDT 0.6B (ONNX)...")
def load_recognizer(num_threads: int = 4) -> sherpa_onnx.OfflineRecognizer:
    model_dir = snapshot_download(
        repo_id="Xavrir/beo-tdt-0.6b-v1",
        allow_patterns=["releases/v0.1-pilot/sherpa_onnx_fp32/*"],
    )
    base = os.path.join(model_dir, "releases", "v0.1-pilot", "sherpa_onnx_fp32")

    recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=os.path.join(base, "encoder.onnx"),
        decoder=os.path.join(base, "decoder.onnx"),
        joiner=os.path.join(base, "joiner.onnx"),
        tokens=os.path.join(base, "tokens.txt"),
        num_threads=num_threads,
        provider="cpu",
        model_type="nemo_transducer",
    )
    return recognizer


def extract_audio_16k_mono(
    video_path: str, wav_path: str, apply_denoise: bool = False
) -> None:
    cmd = ["ffmpeg", "-y", "-i", video_path, "-vn"]
    if apply_denoise:
        # Mengurangi derau latar ringan & frekuensi ekstrem untuk menjaga akurasi TDT
        cmd.extend(["-af", "highpass=f=80,lowpass=f=7600,afftdn=nf=-25"])
    cmd.extend(["-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", wav_path])

    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise RuntimeError(f"Gagal mengekstrak audio via FFmpeg:\n{result.stderr.decode()}")


def format_mmss(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{mins:02d}:{secs:02d}"


def format_srt_time(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def build_srt(segments: list[dict]) -> str:
    lines = []
    for idx, seg in enumerate(segments, start=1):
        start_str = format_srt_time(seg["start"])
        end_str = format_srt_time(seg["end"])
        lines.append(f"{idx}\n{start_str} --> {end_str}\n{seg['text']}\n")
    return "\n".join(lines)


# --- Sidebar Konfigurasi ---
with st.sidebar:
    st.header("Pengaturan Inferensi")
    num_threads = st.slider("Jumlah Thread CPU", min_value=1, max_value=16, value=4)
    chunk_sec = st.slider(
        "Ukuran Segmen Streaming (detik)",
        min_value=3,
        max_value=15,
        value=6,
        help="Semakin kecil durasi, semakin cepat teks pertama muncul di layar.",
    )
    silence_threshold = st.number_input(
        "Ambang Hening (RMS)",
        min_value=0.000,
        max_value=0.050,
        value=0.003,
        step=0.001,
        format="%.3f",
    )
    apply_denoise = st.checkbox(
        "Aktifkan Filter Peredam Bising (FFmpeg)",
        value=True,
        help="Direkomendasikan jika rekaman rapat memiliki suara kipas atau noise latar.",
    )

st.title("🎙️ Transkripsi Video Meeting (Beo TDT 0.6B)")
st.caption(
    "Transkripsi lokal Bahasa Indonesia & Code-Switching (Indo–Inggris) secara progresif."
)

uploaded_video = st.file_uploader(
    "Unggah rekaman video meeting",
    type=["mp4", "mkv", "webm", "mov", "avi"],
)

if uploaded_video is not None:
    col_video, col_transcript = st.columns([1, 1.3], gap="large")

    with col_video:
        st.subheader("Pratinjau Video")
        st.video(uploaded_video)
        start_btn = st.button(
            "Mulai Transkripsi Live", type="primary", use_container_width=True
        )

    with col_transcript:
        st.subheader("Hasil Transkripsi Real-Time")
        metric_col1, metric_col2 = st.columns(2)
        rtf_metric = metric_col1.empty()
        dur_metric = metric_col2.empty()
        progress_bar = st.progress(0)
        transcript_box = st.empty()

        if start_btn:
            recognizer = load_recognizer(num_threads=num_threads)

            with tempfile.TemporaryDirectory() as tmpdir:
                ext = os.path.splitext(uploaded_video.name)[1] or ".mp4"
                video_path = os.path.join(tmpdir, f"input{ext}")
                wav_path = os.path.join(tmpdir, "audio_16k.wav")

                with open(video_path, "wb") as f:
                    f.write(uploaded_video.getbuffer())

                with st.spinner("Mengekstrak audio 16 kHz mono..."):
                    extract_audio_16k_mono(
                        video_path, wav_path, apply_denoise=apply_denoise
                    )

                audio, sample_rate = sf.read(wav_path, dtype="float32", always_2d=True)
                audio = audio[:, 0]  # Ambil channel mono
                total_samples = len(audio)
                total_duration = total_samples / sample_rate
                chunk_samples = int(chunk_sec * sample_rate)

                segments = []
                total_infer_time = 0.0

                for start_idx in range(0, total_samples, chunk_samples):
                    end_idx = min(start_idx + chunk_samples, total_samples)
                    chunk = audio[start_idx:end_idx]

                    start_time_sec = start_idx / sample_rate
                    end_time_sec = end_idx / sample_rate

                    # Lewati segmen hening berdasarkan energi RMS
                    rms = float(np.sqrt(np.mean(np.square(chunk))))
                    if rms >= silence_threshold and len(chunk) > int(0.3 * sample_rate):
                        t0 = time.perf_counter()
                        stream = recognizer.create_stream()
                        stream.accept_waveform(sample_rate, chunk)
                        recognizer.decode_stream(stream)
                        text = stream.result.text.strip()
                        total_infer_time += time.perf_counter() - t0

                        if text:
                            segments.append(
                                {
                                    "start": start_time_sec,
                                    "end": end_time_sec,
                                    "text": text,
                                }
                            )

                    # Pembaruan UI secara real-time setiap segmen selesai
                    progress = min(end_idx / total_samples, 1.0)
                    progress_bar.progress(progress)

                    rtf = (
                        total_infer_time / end_time_sec if end_time_sec > 0 else 0.0
                    )
                    rtf_metric.metric("Real-Time Factor (RTF)", f"{rtf:.3f}x")
                    dur_metric.metric(
                        "Audio Diproses",
                        f"{format_mmss(end_time_sec)} / {format_mmss(total_duration)}",
                    )

                    if segments:
                        rendered_md = "\n\n".join(
                            f"**`[{format_mmss(s['start'])} - {format_mmss(s['end'])}]`** {s['text']}"
                            for s in segments
                        )
                        transcript_box.markdown(rendered_md)
                    else:
                        transcript_box.info("Mendengarkan segmen audio...")

                if segments:
                    st.success("Transkripsi selesai.")
                    full_txt = "\n".join(
                        f"[{format_mmss(s['start'])} - {format_mmss(s['end'])}] {s['text']}"
                        for s in segments
                    )
                    srt_txt = build_srt(segments)

                    dl_col1, dl_col2 = st.columns(2)
                    dl_col1.download_button(
                        "Unduh Transkrip (.txt)",
                        data=full_txt,
                        file_name="transkrip_meeting.txt",
                        mime="text/plain",
                        use_container_width=True,
                    )
                    dl_col2.download_button(
                        "Unduh Subtitle (.srt)",
                        data=srt_txt,
                        file_name="subtitle_meeting.srt",
                        mime="text/plain",
                        use_container_width=True,
                    )
                else:
                    st.warning("Tidak ada percakapan terdeteksi pada video ini.")