<p align="center">
  <img src="promo/logo.jpg" width="260" alt="GhostSub Logo">
</p>

<h1 align="center">GhostSub</h1>

<p align="center">
  <strong>Silent as a ghost, sharp as an owl.</strong><br>
  A non-intrusive, 100% local real-time macOS system audio subtitle &amp; translation overlay powered by Apple Silicon MLX.
</p>

<p align="center">
  <a href="README.md"><strong>English</strong></a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.ja.md">日本語</a>
</p>

---

![GhostSub animated demo](promo/demo.gif)

> Full animated promo videos (synthesized via headless Chrome, no screen recording):
> [English](promo/ghostsub-en.mp4) · [한국어](promo/ghostsub-ko.mp4) · [日本語](promo/ghostsub-ja.mp4)
> To customize or re-render: edit `promo/promo.html` and run `python3 promo/render.py --lang en --out promo/ghostsub-en.mp4`.

## Why GhostSub?

- **No Virtual Audio Drivers (No BlackHole)**: Captures system audio directly via macOS native **Core Audio Process Tap** (`AudioHardwareCreateProcessTap`) with a lock-free ring buffer.
- **Non-Intrusive Floating Overlay**: Always-on-top native Swift `NSPanel` that floats cleanly even over full-screen YouTube, radio, or video players. Drag anywhere to move, resize freely, and hover to reveal the slim control bar.
- **Click-Through Lock (`🔓 → 🔒`)**: Lock the subtitle bar to pass all mouse clicks straight through to video controls underneath, while a tiny clickable `🔒` pill at the top-right corner lets you unlock in place anytime.
- **Scrollable 100-Turn Ephemeral History**: Scroll up with trackpad/wheel to re-read late-arriving translations (up to 100 turns) with smart auto-scroll pause and a `↓ Latest` jump button. **100% in-memory** — nothing is ever written to disk.
- **Pluggable Local MLX Models (`~/Models`)**: Swap STT and translation models freely without changing the UI or audio stack. Models live in a single shared directory (`~/Models`, overridable via `AI_MODELS_DIR`) so multiple local AI projects share weights with zero duplication.
- **Fanless Apple Silicon Friendly**: `Silero VAD` keeps the GPU completely idle during silence/BGM, while KV-cached prefix reuse and token streaming keep latency sub-second on a fanless MacBook Air.

---

## Pluggable Model Architecture

GhostSub decouples **Audio Capture (Swift)**, **VAD (`Silero VAD`)**, **STT (`mlx-audio`)**, and **Translation (`mlx-lm`)**. You can switch models live from the menu bar or plug in any compatible MLX model in [`engine/config.py`](engine/config.py):

```text
~/Models/                         # Shared local model hub (override via AI_MODELS_DIR)
├── audio/
│   └── silero-vad/               # ~2 MB  · Silence/BGM gating (GPU idle when quiet)
├── stt/
│   ├── cohere-transcribe-2.0-nano-bf16/   # ~940 MB · Default ultra-fast STT
│   └── cohere-transcribe-2.0-bf16/        # ~4.0 GB · High-accuracy 2B option (live switchable)
└── translate/
    └── translategemma-4b-it-4bit/         # ~2.1 GB · Default JA/EN -> KO translator (ON/OFF toggle)
```

### Adding or Swapping Any MLX Model
1. Add an entry to `STT_CATALOG` or `TRANSLATE_CATALOG` in [`engine/config.py`](engine/config.py) with its folder name and Hugging Face repo ID (e.g., `Qwen3-ASR`, quantized Cohere Nano 4-bit, or another lightweight MLX LLM translator).
2. Download into `~/Models` using `scripts/setup_models.py`, or symlink an existing local model directory into `~/Models/<category>/`.
3. Turning translation **OFF** in the floating bar immediately unloads the translation model and clears MLX Metal cache (`mx.clear_cache()`), dropping RAM usage under **~1.2 GB**.

---

## Measured Performance (Apple M4 · 32 GB · Fanless MacBook Air)

Benchmarked on 15 seconds of continuous rapid Japanese broadcast speech (`cohere-transcribe-2.0-nano-bf16` + `translategemma-4b-it-4bit`, KV prefix caching + `stream_generate` + dynamic `max_tokens`):

| Metric | Measured Result |
| :--- | :---: |
| **STT Average / Max Latency** | **105 ms** / 204 ms |
| **Translation Time-to-First-Token (TTFT)** | **176 – 288 ms** |
| **Translation Average / Max Completion** | **558 ms** / 750 ms |
| **Total MLX GPU Duty Cycle (non-stop speech)** | **39.1%** *(5.86s compute / 15.0s audio)* |
| **Peak Unified Memory (STT + Translate)** | **~3.5 GB** *(~1.1 GB STT-only)* |
| **Cloud / API Cost** | **$0 (100% Offline)** |

---

## Quick Start

### Requirements
- **macOS 15.0+** on **Apple Silicon (arm64)**
- **Xcode Command Line Tools** (`swiftc`, no full Xcode IDE required)
- **Python 3.12+** (`uv` recommended)

### 1. Clone & Set Up Python MLX Environment
```bash
git clone https://github.com/TodLop/GhostSub.git
cd GhostSub
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e .
```

### 2. Download Local Models into `~/Models`
```bash
# Required: Silero VAD (2 MB) + Cohere Transcribe 2.0 Nano (~940 MB)
.venv/bin/python scripts/setup_models.py

# Optional (for real-time translation): TranslateGemma 4B 4-bit (~2.1 GB)
# 1) Accept the Gemma license at https://huggingface.co/google/translategemma-4b-it
# 2) Authenticate once and download:
.venv/bin/hf auth login
.venv/bin/python scripts/setup_models.py --with-translate
```
*(GhostSub also works immediately in STT-only mode without installing a translation model.)*

### 3. Build & Launch Native macOS App
```bash
./scripts/build_app.sh
open build/GhostSub.app
```

On first launch, grant **System Audio Recording** permission under:
`System Settings > Privacy & Security > Screen & System Audio Recording > GhostSub`, then relaunch the app.

---

## Project Structure

```text
GhostSub/
├── engine/
│   ├── config.py          # ~/Models (AI_MODELS_DIR) & pluggable model catalog
│   ├── protocol.py        # Framed binary stdin (PCM + CTRL) & stdout JSONL IPC
│   ├── vad_stream.py      # Stateful Silero VAD streaming chunker + adaptive intervals
│   ├── stt_engine.py      # Pluggable mlx-audio STT wrapper (Cohere Nano / 2B)
│   ├── translator.py      # KV-cached TranslateGemma 4B streaming translator + unload
│   └── worker.py          # Two-thread MLX worker (VAD reader + serialized GPU loop)
├── macos/
│   ├── Info.plist         # macOS bundle metadata & audio capture usage description
│   ├── AppIcon.icns       # Sonic Owl macOS app icon
│   └── Sources/
│       ├── main.swift             # AppKit accessory entry point
│       ├── AudioTapCapture.swift  # Core Audio Process Tap + lock-free ring buffer + 16kHz resampler
│       ├── WorkerBridge.swift     # Python MLX subprocess bridge & binary IPC
│       ├── SubtitlePanel.swift    # Floating overlay, 100-turn scroll view, hover toolbar, unlock pill
│       └── AppController.swift    # Menu bar controller & UserDefaults persistence
├── scripts/
│   ├── setup_models.py    # Downloads models into ~/Models
│   └── build_app.sh       # Compiles & ad-hoc signs build/GhostSub.app via swiftc
├── promo/                 # Logo, promo.html animation source, headless Chrome renderer, MP4/GIF
└── tests/                 # Portable unit tests (protocol, VAD, dedup, model hub)
```

## Testing & Benchmarking

```bash
# Run unit tests
.venv/bin/python -m unittest discover -s tests -t . -v

# Benchmark real-time streaming latency on any local audio file (requires ffmpeg)
.venv/bin/python -m engine.worker --benchmark-audio path/to/sample.m4a --duration 15 --language ja
```

---

## License & Model Attribution

- **GhostSub Source Code**: Released under the [**MIT License**](LICENSE).
- **Local AI Model Weights**: **Not included in this repository.** Models are downloaded directly by the user from Hugging Face and remain subject to their respective upstream licenses:

| Model | Role | Upstream License |
| :--- | :--- | :--- |
| `mlx-community/silero-vad` | Voice Activity Detection | **MIT License** |
| `mlx-community/cohere-transcribe-2.0-nano-bf16` / `2.0-bf16` | Speech-to-Text (STT) | **Apache-2.0 License** |
| `mlx-community/translategemma-4b-it-4bit` (`google/translategemma-4b-it`) | Neural Translation | **Gemma Terms of Use** *(gated; user acceptance required)* |
