import json
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import sherpa_onnx
import soundfile as sf
import streamlit as st
import streamlit.components.v1 as components
from huggingface_hub import snapshot_download

try:
    import sounddevice as sd
except ImportError:
    sd = None

st.set_page_config(
    page_title="Perkutut TDT - Real-Time Meeting Subtitles",
    page_icon="🎙️",
    layout="wide",
)


# ---------------------------------------------------------
# 1. Loader Model Sherpa-ONNX (Cached)
# ---------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model Perkutut TDT 0.6B dari cache lokal...")
def load_recognizer(num_threads: int = 4) -> sherpa_onnx.OfflineRecognizer:
    model_dir = snapshot_download(
        repo_id="Xavrir/Beo-tdt-0.6b-v1",
        allow_patterns=["releases/v0.1-pilot/sherpa_onnx_fp32/*"],
    )
    base = os.path.join(model_dir, "releases", "v0.1-pilot", "sherpa_onnx_fp32")

    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=os.path.join(base, "encoder.onnx"),
        decoder=os.path.join(base, "decoder.onnx"),
        joiner=os.path.join(base, "joiner.onnx"),
        tokens=os.path.join(base, "tokens.txt"),
        num_threads=num_threads,
        provider="cpu",
        model_type="nemo_transducer",
    )


# ---------------------------------------------------------
# 2. Server Lokal Mini untuk Sinkronisasi Video & Cue JSON
# ---------------------------------------------------------
@st.cache_resource
def get_media_sync_server():
    shared_state = {
        "video_path": None,
        "cues": [],
        "done": False,
        "progress": 0.0,
        "rtf": 0.0,
        "job_id": 0,
    }

    class SyncHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass  # Matikan log HTTP agar terminal bersih

        def do_GET(self):
            if self.path.startswith("/status"):
                payload = json.dumps(
                    {
                        "cues": shared_state["cues"],
                        "done": shared_state["done"],
                        "progress": shared_state["progress"],
                        "rtf": shared_state["rtf"],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if self.path.startswith("/video"):
                vpath = shared_state.get("video_path")
                if not vpath or not os.path.exists(vpath):
                    self.send_error(404, "Video not found")
                    return

                file_size = os.path.getsize(vpath)
                ext = os.path.splitext(vpath)[1].lower()
                mime_map = {
                    ".mp4": "video/mp4",
                    ".webm": "video/webm",
                    ".mkv": "video/x-matroska",
                    ".mov": "video/quicktime",
                }
                content_type = mime_map.get(ext, "video/mp4")

                range_header = self.headers.get("Range")
                if range_header:
                    match = re.search(r"bytes=(\d+)-(\d*)", range_header)
                    if match:
                        start = int(match.group(1))
                        end = int(match.group(2)) if match.group(2) else file_size - 1
                        end = min(end, file_size - 1)
                        length = end - start + 1

                        self.send_response(206)
                        self.send_header("Content-Type", content_type)
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header(
                            "Content-Range", f"bytes {start}-{end}/{file_size}"
                        )
                        self.send_header("Content-Length", str(length))
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.end_headers()

                        with open(vpath, "rb") as f:
                            f.seek(start)
                            remaining = length
                            while remaining > 0:
                                chunk = f.read(min(65536, remaining))
                                if not chunk:
                                    break
                                self.wfile.write(chunk)
                                remaining -= len(chunk)
                        return

                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(file_size))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                with open(vpath, "rb") as f:
                    while True:
                        chunk = f.read(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                return

            self.send_error(404)

    server = ThreadingHTTPServer(("127.0.0.1", 0), SyncHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return port, shared_state


# ---------------------------------------------------------
# 3. Utilitas Audio & Format Subtitle
# ---------------------------------------------------------
def extract_audio_16k_mono(
    video_path: str, wav_path: str, apply_denoise: bool = True
) -> None:
    cmd = ["ffmpeg", "-y", "-i", video_path, "-vn"]
    if apply_denoise:
        cmd.extend(["-af", "highpass=f=80,lowpass=f=7600,afftdn=nf=-25"])
    cmd.extend(["-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", wav_path])

    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise RuntimeError(
            f"Gagal mengekstrak audio via FFmpeg:\n{result.stderr.decode()}"
        )


def decode_chunk(
    recognizer: sherpa_onnx.OfflineRecognizer, audio_chunk: np.ndarray, sr: int = 16000
) -> str:
    stream = recognizer.create_stream()
    stream.accept_waveform(sr, audio_chunk)
    recognizer.decode_stream(stream)
    return stream.result.text.strip()


def background_transcribe_video(
    wav_path: str,
    recognizer: sherpa_onnx.OfflineRecognizer,
    shared_state: dict,
    job_id: int,
    chunk_sec: float = 3.5,
    silence_threshold: float = 0.003,
):
    audio, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    audio = audio[:, 0]
    total_samples = len(audio)
    chunk_samples = int(chunk_sec * sr)

    total_infer = 0.0
    cues = []

    for start_idx in range(0, total_samples, chunk_samples):
        if shared_state["job_id"] != job_id:
            return  # Hentikan jika pengguna mengunggah video baru

        end_idx = min(start_idx + chunk_samples, total_samples)
        chunk = audio[start_idx:end_idx]
        start_sec = start_idx / sr
        end_sec = end_idx / sr

        rms = float(np.sqrt(np.mean(np.square(chunk))))
        if rms >= silence_threshold and len(chunk) > int(0.3 * sr):
            t0 = time.perf_counter()
            text = decode_chunk(recognizer, chunk, sr)
            total_infer += time.perf_counter() - t0

            if text:
                cues.append({"start": start_sec, "end": end_sec, "text": text})
                shared_state["cues"] = list(cues)

        shared_state["progress"] = min(end_idx / total_samples, 1.0)
        shared_state["rtf"] = total_infer / end_sec if end_sec > 0 else 0.0

    shared_state["done"] = True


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
        lines.append(
            f"{idx}\n{format_srt_time(seg['start'])} --> {format_srt_time(seg['end'])}\n{seg['text']}\n"
        )
    return "\n".join(lines)


def render_synced_video_player(port: int, job_id: int):
    html_code = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
      body {{
        margin: 0;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        background: transparent;
        color: #f1f5f9;
      }}
      .layout {{
        display: grid;
        grid-template-columns: 1.25fr 1fr;
        gap: 18px;
        align-items: start;
      }}
      @media (max-width: 900px) {{
        .layout {{ grid-template-columns: 1fr; }}
      }}
      .video-wrapper {{
        position: relative;
        width: 100%;
        background: #000;
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 8px 24px rgba(0,0,0,0.35);
      }}
      video {{
        width: 100%;
        display: block;
        max-height: 460px;
      }}
      .subtitle-overlay {{
        position: absolute;
        bottom: 52px;
        left: 50%;
        transform: translateX(-50%);
        width: 88%;
        text-align: center;
        pointer-events: none;
        z-index: 10;
      }}
      .subtitle-pill {{
        display: inline-block;
        background: rgba(10, 12, 18, 0.84);
        color: #ffffff;
        padding: 8px 16px;
        border-radius: 8px;
        font-size: 1.08rem;
        font-weight: 500;
        line-height: 1.45;
        text-shadow: 0 1px 2px rgba(0,0,0,0.9);
        backdrop-filter: blur(4px);
        transition: opacity 0.12s ease;
      }}
      .subtitle-pill:empty {{
        display: none;
      }}
      .transcript-panel {{
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 12px;
        padding: 14px 16px;
        height: 430px;
        overflow-y: auto;
      }}
      .panel-header {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.85rem;
        color: #9ca3af;
        padding-bottom: 10px;
        margin-bottom: 10px;
        border-bottom: 1px solid #1f2937;
      }}
      .badge {{
        background: #1e293b;
        color: #38bdf8;
        padding: 3px 8px;
        border-radius: 6px;
        font-weight: 600;
      }}
      .cue-item {{
        padding: 8px 10px;
        margin-bottom: 8px;
        border-radius: 8px;
        background: #1f2937;
        font-size: 0.94rem;
        line-height: 1.45;
        cursor: pointer;
        border-left: 3px solid transparent;
        transition: all 0.15s ease;
      }}
      .cue-item:hover {{
        background: #273549;
      }}
      .cue-item.active {{
        background: #1e3a5f;
        border-left-color: #38bdf8;
        color: #ffffff;
      }}
      .cue-time {{
        font-family: monospace;
        font-size: 0.78rem;
        color: #93c5fd;
        margin-right: 6px;
      }}
      .placeholder {{
        color: #6b7280;
        font-style: italic;
        font-size: 0.9rem;
        margin-top: 20px;
        text-align: center;
      }}
    </style>
    </head>
    <body>
      <div class="layout">
        <div class="video-wrapper">
          <video id="meetingVideo" controls autoplay playsinline src="http://127.0.0.1:{port}/video?job={job_id}"></video>
          <div class="subtitle-overlay">
            <span id="liveCaption" class="subtitle-pill"></span>
          </div>
        </div>

        <div class="transcript-panel" id="transcriptPanel">
          <div class="panel-header">
            <span>Transkrip Sinkron (Klik baris untuk lompat waktu)</span>
            <span class="badge" id="statusBadge">Memproses...</span>
          </div>
          <div id="cueList">
            <div class="placeholder">Putar video — subtitle parsial akan muncul otomatis mengikuti ucapan...</div>
          </div>
        </div>
      </div>

      <script>
        const video = document.getElementById("meetingVideo");
        const captionEl = document.getElementById("liveCaption");
        const cueListEl = document.getElementById("cueList");
        const panelEl = document.getElementById("transcriptPanel");
        const statusBadge = document.getElementById("statusBadge");

        let cues = [];
        let isDone = false;
        let lastRenderedCount = -1;
        let lastActiveIdx = -1;

        function fmtTime(sec) {{
          const m = Math.floor(sec / 60).toString().padStart(2, "0");
          const s = Math.floor(sec % 60).toString().padStart(2, "0");
          return `${{m}}:${{s}}`;
        }}

        // Ambil hasil transkripsi progresif dari backend Python
        async function pollStatus() {{
          try {{
            const res = await fetch("http://127.0.0.1:{port}/status?t=" + Date.now());
            const data = await res.json();
            cues = data.cues || [];
            isDone = data.done;
            const pct = Math.round((data.progress || 0) * 100);
            statusBadge.textContent = isDone
              ? `Selesai (RTF ${{data.rtf.toFixed(2)}}x)`
              : `Decoding ${{pct}}%`;
          }} catch (e) {{}}
          if (!isDone) {{
            setTimeout(pollStatus, 300);
          }}
        }}

        // Sinkronkan subtitle & daftar teks dengan detik video yang sedang diputar
        function syncWithPlayback() {{
          const t = video.currentTime || 0;

          // 1. Cari subtitle aktif untuk overlay di video
          let activeIdx = -1;
          for (let i = 0; i < cues.length; i++) {{
            if (t >= cues[i].start && t <= cues[i].end + 0.35) {{
              activeIdx = i;
              break;
            }}
          }}

          if (activeIdx !== -1) {{
            const c = cues[activeIdx];
            const words = c.text.split(/\\s+/);
            const dur = Math.max(c.end - c.start, 0.2);
            const ratio = Math.min(Math.max((t - c.start) / dur, 0.15), 1.0);
            const visibleCount = Math.max(1, Math.ceil(words.length * ratio));
            captionEl.textContent = words.slice(0, visibleCount).join(" ");
          }} else {{
            captionEl.textContent = "";
          }}

          // 2. Tampilkan baris transkrip yang waktunya sudah tercapai oleh video
          const unlocked = cues.filter(c => c.start <= t + 0.1);
          if (unlocked.length !== lastRenderedCount || activeIdx !== lastActiveIdx) {{
            lastRenderedCount = unlocked.length;
            lastActiveIdx = activeIdx;

            if (unlocked.length === 0) {{
              cueListEl.innerHTML = '<div class="placeholder">Menunggu percakapan pada detik video ini...</div>';
            }} else {{
              cueListEl.innerHTML = unlocked.map((c, idx) => {{
                const isAct = (idx === activeIdx) ? "active" : "";
                let displayTxt = c.text;
                if (idx === activeIdx) {{
                  const words = c.text.split(/\\s+/);
                  const dur = Math.max(c.end - c.start, 0.2);
                  const ratio = Math.min(Math.max((t - c.start) / dur, 0.15), 1.0);
                  displayTxt = words.slice(0, Math.max(1, Math.ceil(words.length * ratio))).join(" ");
                }}
                return `<div class="cue-item ${{isAct}}" onclick="seekTo(${{c.start}})">
                  <span class="cue-time">[${{fmtTime(c.start)}}]</span>${{displayTxt}}
                </div>`;
              }}).join("");
              panelEl.scrollTop = panelEl.scrollHeight;
            }}
          }}
        }}

        window.seekTo = function(sec) {{
          video.currentTime = sec;
          video.play();
        }};

        pollStatus();
        setInterval(syncWithPlayback, 100);
      </script>
    </body>
    </html>
    """
    components.html(html_code, height=495)


# ---------------------------------------------------------
# 4. Sidebar Konfigurasi
# ---------------------------------------------------------
with st.sidebar:
    st.header("Pengaturan Model & Audio")
    num_threads = st.slider("Jumlah Thread CPU", min_value=1, max_value=16, value=4)
    chunk_sec = st.slider(
        "Interval Update Subtitle Video (detik)",
        min_value=2.0,
        max_value=8.0,
        value=3.5,
        step=0.5,
        help="Durasi lebih pendek membuat kemunculan subtitle terasa lebih responsif.",
    )
    silence_threshold = st.number_input(
        "Ambang Hening / VAD (RMS)",
        min_value=0.000,
        max_value=0.050,
        value=0.003,
        step=0.001,
        format="%.3f",
    )
    apply_denoise = st.checkbox(
        "Filter Peredam Bising FFmpeg",
        value=True,
        help="Mengurangi noise latar agar akurasi Perkutut TDT tetap terjaga.",
    )

st.title("🎙️ Real-Time Meeting Subtitles (Perkutut TDT 0.6B)")
st.caption(
    "Transkripsi lokal Bahasa Indonesia & Code-Switching (Indo–Inggris) dengan sinkronisasi subtitle langsung."
)

tab_video, tab_mic = st.tabs(
    ["🎬 Video Meeting (Live Subtitle)", "🎤 Live Microphone Streaming"]
)

# =========================================================
# TAB 1: UPLOAD VIDEO DENGAN LIVE SUBTITLE OVERLAY
# =========================================================
with tab_video:
    uploaded_video = st.file_uploader(
        "Unggah video rekaman rapat (.mp4, .mkv, .webm, .mov)",
        type=["mp4", "mkv", "webm", "mov", "avi"],
    )

    if uploaded_video is not None:
        port, shared_state = get_media_sync_server()
        file_sig = f"{uploaded_video.name}_{uploaded_video.size}_{chunk_sec}_{apply_denoise}"

        if st.session_state.get("active_video_sig") != file_sig:
            recognizer = load_recognizer(num_threads=num_threads)

            # Simpan file ke direktori sementara persisten selama sesi
            if "work_dir" not in st.session_state:
                st.session_state["work_dir"] = tempfile.mkdtemp()

            ext = os.path.splitext(uploaded_video.name)[1] or ".mp4"
            video_path = os.path.join(st.session_state["work_dir"], f"meeting{ext}")
            wav_path = os.path.join(st.session_state["work_dir"], "audio_16k.wav")

            with open(video_path, "wb") as f:
                f.write(uploaded_video.getbuffer())

            with st.spinner("Menyiapkan aliran audio & sinkronisasi subtitle..."):
                extract_audio_16k_mono(video_path, wav_path, apply_denoise=apply_denoise)

            new_job_id = shared_state["job_id"] + 1
            shared_state.update(
                {
                    "video_path": video_path,
                    "cues": [],
                    "done": False,
                    "progress": 0.0,
                    "rtf": 0.0,
                    "job_id": new_job_id,
                }
            )
            st.session_state["active_video_sig"] = file_sig
            st.session_state["active_job_id"] = new_job_id

            worker = threading.Thread(
                target=background_transcribe_video,
                args=(
                    wav_path,
                    recognizer,
                    shared_state,
                    new_job_id,
                    chunk_sec,
                    silence_threshold,
                ),
                daemon=True,
            )
            worker.start()

        render_synced_video_player(port, st.session_state["active_job_id"])

        col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
        with col_btn1:
            if st.button("Segarkan Tombol Unduh Transkrip", use_container_width=True):
                st.rerun()

        if shared_state["cues"]:
            full_txt = "\n".join(
                f"[{format_mmss(c['start'])} - {format_mmss(c['end'])}] {c['text']}"
                for c in shared_state["cues"]
            )
            srt_txt = build_srt(shared_state["cues"])
            with col_btn2:
                st.download_button(
                    "Unduh Transkrip (.txt)",
                    data=full_txt,
                    file_name="transkrip_meeting.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
            with col_btn3:
                st.download_button(
                    "Unduh Subtitle (.srt)",
                    data=srt_txt,
                    file_name="subtitle_meeting.srt",
                    mime="text/plain",
                    use_container_width=True,
                )

# =========================================================
# TAB 2: STREAMING MIKROFON REAL-TIME (LO-4 COMPLIANCE)
# =========================================================
with tab_mic:
    st.markdown(
        "Mode ini menangkap audio mikrofon secara kontinu dan memperbarui **teks parsial secara langsung saat Anda masih berbicara**."
    )

    if sd is None:
        st.error(
            "Pustaka `sounddevice` belum terpasang. Jalankan `pip install sounddevice` di terminal lalu muat ulang halaman."
        )
    else:
        if "mic_running" not in st.session_state:
            st.session_state.mic_running = False
        if "mic_history" not in st.session_state:
            st.session_state.mic_history = []

        c1, c2, c3 = st.columns([1, 1, 1])
        if c1.button("▶️ Mulai Live Streaming Mic", type="primary", use_container_width=True):
            st.session_state.mic_running = True
            st.rerun()
        if c2.button("⏹️ Hentikan Mic", use_container_width=True):
            st.session_state.mic_running = False
            st.rerun()
        if c3.button("🗑️ Bersihkan Teks", use_container_width=True):
            st.session_state.mic_history = []
            st.rerun()

        live_status = st.empty()
        partial_box = st.empty()
        history_box = st.empty()

        def render_mic_history():
            if st.session_state.mic_history:
                md = "\n\n".join(
                    f"**`[{item['time']}]`** {item['text']}"
                    for item in st.session_state.mic_history
                )
                history_box.markdown(md)
            else:
                history_box.info("Belum ada kalimat final. Klik 'Mulai Live Streaming Mic' dan mulai berbicara.")

        render_mic_history()

        if st.session_state.mic_running:
            recognizer = load_recognizer(num_threads=num_threads)
            audio_q: queue.Queue = queue.Queue()
            sample_rate = 16000
            block_size = int(sample_rate * 0.25)  # 250 ms per frame

            def audio_callback(indata, frames, time_info, status):
                audio_q.put(indata[:, 0].copy())

            live_status.success("🔴 Mendengarkan mikrofon secara real-time... Silakan berbicara.")

            utterance_buf = np.zeros(0, dtype=np.float32)
            last_infer_len = 0
            silence_frames = 0

            with sd.InputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                blocksize=block_size,
                callback=audio_callback,
            ):
                while st.session_state.mic_running:
                    try:
                        frame = audio_q.get(timeout=0.5)
                    except queue.Empty:
                        continue

                    rms = float(np.sqrt(np.mean(np.square(frame))))
                    if rms >= silence_threshold:
                        silence_frames = 0
                        utterance_buf = np.concatenate([utterance_buf, frame])
                    else:
                        if len(utterance_buf) > 0:
                            silence_frames += 1
                            utterance_buf = np.concatenate([utterance_buf, frame])

                    # Update partial transcription setiap ~0.75 detik ucapan baru
                    if (
                        len(utterance_buf) - last_infer_len >= int(sample_rate * 0.75)
                        and len(utterance_buf) >= int(sample_rate * 0.5)
                    ):
                        partial_text = decode_chunk(recognizer, utterance_buf, sample_rate)
                        last_infer_len = len(utterance_buf)
                        if partial_text:
                            partial_box.warning(f"💬 *(Partial)* {partial_text}...")

                    # Finalisasi kalimat jika jeda hening >= 1.0 detik (4 frame) atau durasi >= 9 detik
                    if len(utterance_buf) > 0 and (
                        silence_frames >= 4 or len(utterance_buf) >= int(sample_rate * 9.0)
                    ):
                        final_text = decode_chunk(recognizer, utterance_buf, sample_rate)
                        if final_text:
                            st.session_state.mic_history.append(
                                {
                                    "time": time.strftime("%H:%M:%S"),
                                    "text": final_text,
                                }
                            )
                            render_mic_history()
                        partial_box.empty()
                        utterance_buf = np.zeros(0, dtype=np.float32)
                        last_infer_len = 0
                        silence_frames = 0