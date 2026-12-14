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
    page_title="Perkutut TDT v1.0 - Real-Time Meeting Subtitles",
    page_icon="🎙️",
    layout="wide",
)


@st.cache_resource(show_spinner="Memuat model Perkutut TDT 0.6B v1.0 (sel_int8)...")
def load_recognizer(num_threads: int = 8) -> sherpa_onnx.OfflineRecognizer:
    model_dir = snapshot_download(
        repo_id="Xavrir/perkutut-tdt-0.6b-v1",
        allow_patterns=["releases/v1.0/sherpa_onnx/*"],
    )
    base = os.path.join(model_dir, "releases", "v1.0", "sherpa_onnx")

    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=os.path.join(base, "encoder.int8.onnx"),
        decoder=os.path.join(base, "decoder.onnx"),
        joiner=os.path.join(base, "joiner.onnx"),
        tokens=os.path.join(base, "tokens.txt"),
        model_type="nemo_transducer",
        sample_rate=16000,
        feature_dim=128,
        decoding_method="greedy_search",
        num_threads=num_threads,
        provider="cpu",
    )


@st.cache_resource
def get_media_sync_server():
    shared_state = {
        "video_path": None,
        "cues": [],
        "done": False,
        "progress": 0.0,
        "rtfx": 0.0,
        "job_id": 0,
    }

    class SyncHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path.startswith("/status"):
                payload = json.dumps(
                    {
                        "cues": shared_state["cues"],
                        "done": shared_state["done"],
                        "progress": shared_state["progress"],
                        "rtfx": shared_state["rtfx"],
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


def extract_audio_16k_mono(
    video_path: str, wav_path: str, apply_denoise: bool = False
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


def decode_with_timestamps(
    recognizer: sherpa_onnx.OfflineRecognizer, audio_chunk: np.ndarray, sr: int = 16000
):
    stream = recognizer.create_stream()
    stream.accept_waveform(sr, audio_chunk)
    recognizer.decode_stream(stream)
    return stream.result


def decode_text(
    recognizer: sherpa_onnx.OfflineRecognizer, audio_chunk: np.ndarray, sr: int = 16000
) -> str:
    return decode_with_timestamps(recognizer, audio_chunk, sr).text.strip()


def find_pause_aware_segments(
    audio: np.ndarray,
    sr: int,
    min_chunk_sec: float = 12.0,
    max_chunk_sec: float = 28.0,
    single_shot_limit_sec: float = 36.0,
) -> list[tuple[int, int]]:
    """Split long audio at low-energy pauses so words are not cut mid-syllable."""
    total_samples = len(audio)
    total_sec = total_samples / sr
    if total_sec <= single_shot_limit_sec:
        return [(0, total_samples)]

    win = int(0.05 * sr)
    n_frames = total_samples // win
    if n_frames <= 0:
        return [(0, total_samples)]

    trimmed = audio[: n_frames * win].reshape(n_frames, win)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1))

    segments = []
    cur = 0
    while cur < total_samples:
        rem_sec = (total_samples - cur) / sr
        if rem_sec <= max_chunk_sec:
            segments.append((cur, total_samples))
            break
        f_start = min(int((cur / sr + min_chunk_sec) / 0.05), n_frames - 1)
        f_end = min(int((cur / sr + max_chunk_sec) / 0.05), n_frames - 1)
        best_rel = int(np.argmin(rms[f_start : f_end + 1]))
        cut_sample = (f_start + best_rel) * win
        if cut_sample <= cur:
            cut_sample = min(cur + int(max_chunk_sec * sr), total_samples)
        segments.append((cur, cut_sample))
        cur = cut_sample

    return segments


def tokens_to_subtitle_cues(
    tokens: list[str],
    timestamps: list[float],
    offset_sec: float,
    chunk_end_sec: float,
    max_cue_sec: float = 4.0,
    max_words_per_cue: int = 14,
    pause_gap_sec: float = 0.75,
) -> list[dict]:
    """Assemble SentencePiece tokens into word-timed cues without slicing audio."""
    if not tokens or len(tokens) != len(timestamps):
        return []

    words = []
    for tok, ts in zip(tokens, timestamps):
        abs_t = offset_sec + float(ts)
        # SentencePiece word boundary starts with a leading space or U+2581
        starts_word = tok.startswith(" ") or tok.startswith("\u2581")
        piece = tok.lstrip(" \u2581")
        if not piece:
            continue
        if starts_word or not words:
            words.append({"text": piece, "start": abs_t, "end": abs_t + 0.08})
        else:
            words[-1]["text"] += piece
            words[-1]["end"] = abs_t + 0.08

    if not words:
        return []

    for i in range(len(words) - 1):
        words[i]["end"] = max(words[i]["end"], min(words[i + 1]["start"], words[i]["start"] + 1.2))
    words[-1]["end"] = min(chunk_end_sec, max(words[-1]["end"], words[-1]["start"] + 0.35))

    cues = []
    buf = []
    for idx, w in enumerate(words):
        if buf:
            gap = w["start"] - buf[-1]["end"]
            dur = w["end"] - buf[0]["start"]
            prev_ended_sentence = buf[-1]["text"][-1] in ".?!"
            if (
                (prev_ended_sentence and len(buf) >= 2)
                or gap >= pause_gap_sec
                or dur >= max_cue_sec
                or len(buf) >= max_words_per_cue
            ):
                cues.append(
                    {
                        "start": buf[0]["start"],
                        "end": buf[-1]["end"],
                        "text": " ".join(x["text"] for x in buf),
                    }
                )
                buf = []
        buf.append(w)

    if buf:
        cues.append(
            {
                "start": buf[0]["start"],
                "end": buf[-1]["end"],
                "text": " ".join(x["text"] for x in buf),
            }
        )
    return cues


def background_transcribe_video(
    wav_path: str,
    recognizer: sherpa_onnx.OfflineRecognizer,
    shared_state: dict,
    job_id: int,
    max_cue_sec: float = 4.0,
    silence_threshold: float = 0.002,
):
    audio, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    audio = audio[:, 0]
    total_samples = len(audio)
    segments = find_pause_aware_segments(audio, sr)

    total_infer = 0.0
    cues = []

    for start_idx, end_idx in segments:
        if shared_state["job_id"] != job_id:
            return

        chunk = audio[start_idx:end_idx]
        start_sec = start_idx / sr
        end_sec = end_idx / sr

        rms = float(np.sqrt(np.mean(np.square(chunk))))
        if rms >= silence_threshold and len(chunk) > int(0.3 * sr):
            t0 = time.perf_counter()
            res = decode_with_timestamps(recognizer, chunk, sr)
            total_infer += time.perf_counter() - t0

            chunk_cues = tokens_to_subtitle_cues(
                list(res.tokens),
                list(res.timestamps),
                offset_sec=start_sec,
                chunk_end_sec=end_sec,
                max_cue_sec=max_cue_sec,
            )
            if chunk_cues:
                cues.extend(chunk_cues)
                shared_state["cues"] = list(cues)
            elif res.text.strip():
                cues.append({"start": start_sec, "end": end_sec, "text": res.text.strip()})
                shared_state["cues"] = list(cues)

        shared_state["progress"] = min(end_idx / total_samples, 1.0)
        shared_state["rtfx"] = end_sec / total_infer if total_infer > 0 else 0.0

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
        background: rgba(10, 12, 18, 0.86);
        color: #ffffff;
        padding: 8px 16px;
        border-radius: 8px;
        font-size: 1.08rem;
        font-weight: 500;
        line-height: 1.45;
        text-shadow: 0 1px 2px rgba(0,0,0,0.9);
        backdrop-filter: blur(4px);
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
          <video id="meetingVideo" controls playsinline src="http://127.0.0.1:{port}/video?job={job_id}"></video>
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
            <div class="placeholder">Memproses transkrip dengan Perkutut v1.0...</div>
          </div>
        </div>
      </div>

      <script>
        const video = document.getElementById("meetingVideo");
        const captionEl = document.getElementById("liveCaption");
        const cueListEl = document.getElementById("cueList");
        const statusBadge = document.getElementById("statusBadge");

        let cues = [];
        let isDone = false;
        let lastRenderedKey = "";

        function fmtTime(sec) {{
          const m = Math.floor(sec / 60).toString().padStart(2, "0");
          const s = Math.floor(sec % 60).toString().padStart(2, "0");
          return `${{m}}:${{s}}`;
        }}

        async function pollStatus() {{
          try {{
            const res = await fetch("http://127.0.0.1:{port}/status?t=" + Date.now());
            const data = await res.json();
            cues = data.cues || [];
            isDone = data.done;
            const pct = Math.round((data.progress || 0) * 100);
            statusBadge.textContent = isDone
              ? `Selesai (${{(data.rtfx || 0).toFixed(1)}}x real-time)`
              : `Decoding ${{pct}}%`;
          }} catch (e) {{}}
          if (!isDone) {{
            setTimeout(pollStatus, 250);
          }}
        }}

        function syncWithPlayback() {{
          const t = video.currentTime || 0;

          let activeIdx = -1;
          for (let i = 0; i < cues.length; i++) {{
            if (t >= cues[i].start - 0.08 && t <= cues[i].end + 0.35) {{
              activeIdx = i;
              break;
            }}
          }}

          captionEl.textContent = activeIdx !== -1 ? cues[activeIdx].text : "";

          const renderKey = `${{cues.length}}:${{activeIdx}}`;
          if (renderKey !== lastRenderedKey) {{
            lastRenderedKey = renderKey;
            if (cues.length === 0) {{
              cueListEl.innerHTML = '<div class="placeholder">Memproses transkrip...</div>';
            }} else {{
              cueListEl.innerHTML = cues.map((c, idx) => {{
                const isAct = idx === activeIdx ? "active" : "";
                return `<div class="cue-item ${{isAct}}" onclick="seekTo(${{c.start}})">
                  <span class="cue-time">[${{fmtTime(c.start)}}]</span>${{c.text}}
                </div>`;
              }}).join("");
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


with st.sidebar:
    st.header("Pengaturan Model & Audio")
    num_threads = st.slider("Jumlah Thread CPU", min_value=1, max_value=16, value=8)
    max_cue_sec = st.slider(
        "Durasi Maksimal Baris Subtitle (detik)",
        min_value=2.0,
        max_value=8.0,
        value=4.0,
        step=0.5,
        help="Memecah tampilan subtitle memakai timestamp token tanpa memotong audio di tengah kata.",
    )
    silence_threshold = st.number_input(
        "Ambang Hening / VAD (RMS)",
        min_value=0.000,
        max_value=0.050,
        value=0.002,
        step=0.001,
        format="%.3f",
    )
    apply_denoise = st.checkbox(
        "Filter Peredam Bising FFmpeg (hanya untuk mic noisy)",
        value=False,
        help="Biarkan mati untuk podcast atau video yang audionya sudah bersih.",
    )

st.title("🎙️ Real-Time Meeting Subtitles (Perkutut TDT 0.6B v1.0)")
st.caption(
    "Perkutut v1.0 selective INT8 (910 MB, 128-mel) · Pause-aware chunking + token-timestamp subtitle sync."
)

tab_video, tab_mic = st.tabs(
    ["🎬 Video Meeting (Live Subtitle)", "🎤 Live Microphone Streaming"]
)

with tab_video:
    uploaded_video = st.file_uploader(
        "Unggah video rekaman rapat (.mp4, .mkv, .webm, .mov)",
        type=["mp4", "mkv", "webm", "mov", "avi"],
    )

    if uploaded_video is not None:
        port, shared_state = get_media_sync_server()
        file_sig = f"upload_{uploaded_video.name}_{uploaded_video.size}_{max_cue_sec}_{apply_denoise}"

        if st.session_state.get("active_video_sig") != file_sig:
            recognizer = load_recognizer(num_threads=num_threads)

            if "work_dir" not in st.session_state:
                st.session_state["work_dir"] = tempfile.mkdtemp()

            ext = os.path.splitext(uploaded_video.name)[1] or ".mp4"
            video_path = os.path.join(st.session_state["work_dir"], f"meeting{ext}")
            wav_path = os.path.join(st.session_state["work_dir"], "audio_16k.wav")

            with open(video_path, "wb") as f:
                f.write(uploaded_video.getbuffer())

            with st.spinner("Menyiapkan audio 16 kHz mono & transkripsi Perkutut v1.0..."):
                extract_audio_16k_mono(video_path, wav_path, apply_denoise=apply_denoise)

            new_job_id = shared_state["job_id"] + 1
            shared_state.update(
                {
                    "video_path": video_path,
                    "cues": [],
                    "done": False,
                    "progress": 0.0,
                    "rtfx": 0.0,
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
                    max_cue_sec,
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
                history_box.info(
                    "Belum ada kalimat final. Klik 'Mulai Live Streaming Mic' dan mulai berbicara."
                )

        render_mic_history()

        if st.session_state.mic_running:
            recognizer = load_recognizer(num_threads=num_threads)
            audio_q: queue.Queue = queue.Queue()
            sample_rate = 16000
            block_size = int(sample_rate * 0.25)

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

                    if (
                        len(utterance_buf) - last_infer_len >= int(sample_rate * 0.75)
                        and len(utterance_buf) >= int(sample_rate * 0.5)
                    ):
                        partial_text = decode_text(recognizer, utterance_buf, sample_rate)
                        last_infer_len = len(utterance_buf)
                        if partial_text:
                            partial_box.warning(f"💬 *(Partial)* {partial_text}...")

                    if len(utterance_buf) > 0 and (
                        silence_frames >= 4 or len(utterance_buf) >= int(sample_rate * 12.0)
                    ):
                        final_text = decode_text(recognizer, utterance_buf, sample_rate)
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
