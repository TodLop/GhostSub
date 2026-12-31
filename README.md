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
- **Hold One Line (`📌`)**: Click any subtitle to keep it at the top of the bar with the original and its translation side by side while live captions keep flowing below. Click the pin (or the line again) to let it go. A line held mid-sentence keeps filling in, and while the bar is click-through locked you can hold the current line from the menu bar.
- **Scrollable 100-Turn Ephemeral History**: Scroll up with trackpad/wheel to re-read late-arriving translations (up to 100 turns) with smart auto-scroll pause and a `↓ Latest` jump button. **100% in-memory** — nothing is ever written to disk.
- **Pluggable Local MLX Models (`~/Models`)**: Swap STT and translation models freely without changing the UI or audio stack. Models live in a single shared directory (`~/Models`, overridable via `AI_MODELS_DIR`) so multiple local AI projects share weights with zero duplication.
- **16 GB Mac mini & Fanless MacBook Ready**: `Silero VAD` runs in pure NumPy on CPU (`0.162 ms/frame`, zero GPU wakeups and zero MLX thread contention), MLX Metal cache limits + idle/pause auto-unload free memory automatically, and the built-in **16 GB Preset** (`Cohere Nano 8-bit` + `HY-MT 1.8B 4-bit`) cuts active RAM to **~1.9 GB**.

---

## Pluggable Model Architecture

GhostSub decouples **Audio Capture (Swift)**, **VAD (`Silero VAD`)**, **STT (`mlx-audio`)**, and **Translation (`mlx-lm`)**. You can switch models live from the menu bar or plug in any compatible MLX model in [`engine/config.py`](engine/config.py):

```text
~/Models/                         # Shared local model hub (override via AI_MODELS_DIR)
├── audio/
│   └── silero-vad/               # ~2 MB   · Silence/BGM gating (runs on CPU stream; GPU idle when quiet)
├── stt/
│   ├── cohere-transcribe-2.0-nano-8bit/   # ~542 MB · 16 GB Mac recommended ultra-light STT
│   ├── cohere-transcribe-2.0-nano-bf16/   # ~899 MB · Standard BF16 fast STT
│   └── cohere-transcribe-2.0-bf16/        # ~4.0 GB · High-accuracy 2B option (live switchable)
└── translate/
    ├── HY-MT1.5-1.8B-4bit/                # ~970 MB · 16 GB ultra-light dedicated translator (non-gated)
    ├── Qwen3-1.7B-4bit/                   # ~1.0 GB · Apache-2.0 ultra-light alternative (non-gated)
    └── translategemma-4b-it-4bit/         # ~2.1 GB · High-quality 4B translator (gated; ON/OFF toggle)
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
| **Peak Unified Memory (32 GB Standard Preset)** | **~3.6 GB** *(~1.1 GB STT-only / idle auto-sleep)* |
| **Active Unified Memory (16 GB Preset · Nano 8-bit + HY-MT 1.8B)** | **~1.78 GB** *(peak ~1.96 GB, -51% vs Standard)* |
| **Cloud / API Cost** | **$0 (100% Offline)** |

### Live App Resource Optimization (Before vs After · 10s Active Video Playback)

Measured live with macOS `top` / `footprint` (`phys_footprint`) and `IOAccelerator` GPU stats on Apple M4 (10-core CPU, 32 GB RAM) while actively captioning & translating live video audio:

| Live Metric (10s avg) | Initial Baseline | Optimized (`32 GB` Preset) | Optimized (`16 GB` Preset) | Reduction vs Baseline |
| :--- | :---: | :---: | :---: | :---: |
| **Combined Physical Memory (`phys_footprint`)** | 3,642 MB | 3,603 MB | **1,987 MB** *(worker 1,877 MB)* | **-45.4%** |
| **Python MLX Worker CPU** *(1 core = 100%)* | 28.0% | 22.0% | **20.6%** *(~2.1% of 10 cores)* | **-26.4%** |
| **System GPU Utilization** *(incl. video playback)* | 97.1% | 70.7% | **68.5%** | **-28.6%p** |
| **System GPU Memory (`GPUInUse`) avg / peak** | 6,224 MB / 7,889 MB | 2,842 MB / 4,204 MB | **1,874 MB / 2,863 MB** | **-70% avg / -64% peak** |

Key optimizations behind these reductions:
- **Pure-NumPy CPU Silero VAD (`0.162 ms/frame`)**: Eliminates 31 Hz GPU wakeups and MLX cross-thread scheduler contention (numerically identical within `7.08e-8`).
- **MLX Metal Cache Limit & Auto-Sleep**: Caps Metal buffer cache (`256 MB` standard / `128 MB` eco), trims cache after 10s silence, and auto-unloads the translator after 30s pause or 3m silence.
- **16 GB Quantized Model Preset**: Swaps BF16 STT + 4B translator (`3.02 GB` weights) for `Cohere Nano 8-bit` + `HY-MT 1.8B 4-bit` (`1.51 GB` weights, `-50%`).
- **Higher-Accuracy Full-Sentence Translation**: Fixes double-`<bos>` KV prefix cache tokenization in TranslateGemma, relaxes VAD pause/length limits (`0.65s / 7.5s`), and coalesces mid-sentence pauses before translating.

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
# Option A (Recommended for 16 GB Mac mini / MacBook — ~1.5 GB total, no HF login required):
.venv/bin/python scripts/setup_models.py --preset 16gb

# Option B (Auto-detect Mac RAM: <=18 GB -> 16gb preset, >18 GB -> standard):
.venv/bin/python scripts/setup_models.py --preset auto

# Option C (Standard high-quality TranslateGemma 4B — requires HF login & Gemma license):
# 1) Accept the Gemma license at https://huggingface.co/google/translategemma-4b-it
# 2) Authenticate once and download:
.venv/bin/hf auth login
.venv/bin/python scripts/setup_models.py --preset standard --with-translate

# Check installed models & disk usage anytime:
.venv/bin/python scripts/setup_models.py --list
```
*(GhostSub also works immediately in STT-only mode without installing a translation model. First-time launch on <=18 GB Macs automatically defaults to the 16 GB preset; switch presets live anytime from the menu bar.)*

### 3. Build & Install Native macOS App
```bash
# Build locally into build/GhostSub.app
./scripts/build_app.sh
open build/GhostSub.app

# Or build and install directly to /Applications/GhostSub.app
./scripts/build_app.sh --install
open -a GhostSub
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
| `mlx-community/cohere-transcribe-2.0-nano-8bit` / `nano-bf16` / `2.0-bf16` | Speech-to-Text (STT) | **Apache-2.0 License** |
| `mlx-community/translategemma-4b-it-4bit` (`google/translategemma-4b-it`) | Neural Translation (4B) | **Gemma Terms of Use** *(gated; user acceptance required)* |
| `mlx-community/HY-MT1.5-1.8B-4bit` (`tencent/HY-MT1.5-1.8B`) | Lightweight Translation (1.8B) | **Tencent HY Community License / CC-BY-NC-ND 4.0** *(non-commercial / regional terms apply)* |
| `mlx-community/Qwen3-1.7B-4bit` (`Qwen/Qwen3-1.7B`) | Lightweight Translation Alternative (1.7B) | **Apache-2.0 License** |
