<p align="center">
  <img src="promo/logo.jpg" width="260" alt="GhostSub 로고">
</p>

<h1 align="center">GhostSub</h1>

<p align="center">
  <strong>유령처럼 조용하고, 올빼미처럼 예민하게.</strong><br>
  Apple Silicon MLX 기반 100% 로컬 · 비간섭 macOS 실시간 시스템 오디오 자막 &amp; 번역 오버레이
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="README.ko.md"><strong>한국어</strong></a> ·
  <a href="README.ja.md">日本語</a>
</p>

---

![GhostSub 애니메이션 데모](promo/demo.gif)

> 소개 애니메이션 영상 (실제 화면 녹화가 아닌 헤드리스 Chrome 기반 결정론적 렌더링):
> [한국어](promo/ghostsub-ko.mp4) · [English](promo/ghostsub-en.mp4) · [日本語](promo/ghostsub-ja.mp4)
> 내용을 수정하려면 `promo/promo.html`을 고치고 `python3 promo/render.py --lang ko --out promo/ghostsub-ko.mp4`를 실행하세요.

## 주요 특징

- **가상 오디오 드라이버 불필요 (No BlackHole)**: macOS 네이티브 **Core Audio Process Tap** (`AudioHardwareCreateProcessTap`)과 Lock-Free RingBuffer로 유튜브·라디오·브라우저 등 시스템 사운드를 직접 캡처합니다.
- **비간섭 플로팅 자막 바**: 네이티브 Swift `NSPanel`로 제작되어 전체화면 영상 위에도 깔끔하게 뜹니다. 자유로운 드래그 이동·리사이즈, 호버 시에만 나타나는 슬림 툴바(좌측 상단 `✕` 종료 버튼 포함)를 지원합니다.
- **클릭 통과 잠금 (`🔓 → 🔒`)**: 잠금을 켜면 자막 영역 뒤의 유튜브 재생바·버튼을 그대로 클릭할 수 있으며, 우측 상단의 초소형 주황색 `🔒` 버튼을 눌러 제자리에서 즉시 잠금을 해제할 수 있습니다.
- **한 줄 붙잡아두기 (`📌`)**: 자막을 누르면 그 줄만 원문과 번역이 나란히 위에 남고, 아래에서는 실시간 자막이 계속 흘러갑니다. 핀이나 같은 줄을 다시 누르면 놓습니다. 말하는 도중에 붙잡아도 나머지 문장과 번역이 마저 채워지며, 클릭 통과 잠금 중에는 메뉴 막대의 `지금 자막 붙잡아두기`로 붙잡을 수 있습니다.
- **100턴 스크롤 과거 기록 (완전 일회성)**: 트랙패드·마우스 휠로 위로 올려 최근 100턴까지의 번역·원문을 다시 읽을 수 있습니다(위로 스크롤 시 자동 스크롤 일시정지 + `↓ 최신` 복귀 버튼). 자막은 **100% 메모리에만 보관**되며 디스크에 절대 저장되지 않습니다.
- **자유로운 로컬 MLX 모델 교체 (`~/Models`)**: UI나 오디오 캡처 코드를 건드리지 않고 STT·번역 모델을 마음대로 갈아끼울 수 있습니다. 모든 모델은 공유 허브(`~/Models`, 환경변수 `AI_MODELS_DIR`)에서 읽어 다른 로컬 AI 프로젝트와 중복 저장 없이 공유합니다.
- **16 GB 맥미니·팬리스 맥북 최적화**: `Silero VAD`를 순수 NumPy CPU(`0.162 ms/프레임`)로 완전 분리해 무음 구간 GPU 깨움과 MLX 스레드 경합을 없애고, MLX Metal 캐시 상한 + 일시정지/무음 자동 절전 언로드 + **16 GB 초경량 프리셋**(`Nano 8-bit` + `HY-MT 1.8B`)으로 활성 메모리를 **~1.9 GB**까지 낮췄습니다.

---

## 자유로운 모델 교체 구조 (Pluggable MLX)

GhostSub은 **오디오 캡처(Swift)** · **VAD(`Silero VAD`)** · **STT(`mlx-audio`)** · **번역(`mlx-lm`)** 이 완전히 분리되어 있습니다. 상단 메뉴바에서 모델을 즉시 전환하거나, [`engine/config.py`](engine/config.py)에 원하는 MLX 모델을 몇 줄만 추가해 바로 사용할 수 있습니다.

```text
~/Models/                         # 중앙 로컬 모델 허브 (AI_MODELS_DIR로 경로 변경 가능)
├── audio/
│   └── silero-vad/               # ~2 MB   · 무음/BGM 필터링 (CPU 스트림 실행 · 미발화 시 GPU 완전 휴면)
├── stt/
│   ├── cohere-transcribe-2.0-nano-8bit/   # ~542 MB · 16 GB 맥 추천 초경량 8-bit STT
│   ├── cohere-transcribe-2.0-nano-bf16/   # ~899 MB · 표준 BF16 초고속 STT
│   └── cohere-transcribe-2.0-bf16/        # ~4.0 GB · 고정밀 2B 옵션 (메뉴바에서 실시간 전환)
└── translate/
    ├── HY-MT1.5-1.8B-4bit/                # ~970 MB · 16 GB 초경량 전용 번역 모델 (로그인 불필요)
    ├── Qwen3-1.7B-4bit/                   # ~1.0 GB · Apache-2.0 초경량 번역 대안 (로그인 불필요)
    └── translategemma-4b-it-4bit/         # ~2.1 GB · 고품질 4B 번역 모델 (게이트 · ON/OFF 시 즉시 해제)
```

### 원하는 모델로 교체·추가하는 법
1. [`engine/config.py`](engine/config.py)의 `STT_CATALOG` 또는 `TRANSLATE_CATALOG`에 폴더명과 Hugging Face 저장소 ID를 추가합니다(예: `Qwen3-ASR`, 4-bit 양자화 STT, 다른 경량 MLX 번역 LLM 등).
2. `scripts/setup_models.py`로 내려받거나, 이미 보유한 로컬 모델 폴더를 `~/Models/<카테고리>/` 아래로 심볼릭 링크 연결합니다.
3. 플로팅 바에서 **번역 OFF**를 누르면 번역 모델이 즉시 언로드되고 MLX Metal 캐시(`mx.clear_cache()`)가 회수되어 전체 메모리가 **~1.2 GB 이하**로 내려갑니다.

---

## 실측 성능 (Apple M4 · 32 GB · 팬리스 MacBook Air)

연속 일본어 라디오 방송 15초 구간 실측 (`cohere-transcribe-2.0-nano-bf16` + `translategemma-4b-it-4bit`, KV 프리픽스 캐싱 + `stream_generate` + 동적 `max_tokens`):

| 항목 | 실측 결과 |
| :--- | :---: |
| **STT 평균 / 최대 지연** | **105 ms** / 204 ms |
| **번역 첫 글자 출력 (TTFT)** | **176 – 288 ms** |
| **번역 문장 완료 평균 / 최대** | **558 ms** / 750 ms |
| **전체 MLX GPU 점유율 (쉬지 않는 연속 발화 기준)** | **39.1%** *(5.86초 연산 / 15.0초 오디오)* |
| **통합 메모리 점유 (32 GB 표준 프리셋)** | **~3.6 GB** *(STT 단독 / 절전 대기 시 ~1.1 GB)* |
| **통합 메모리 점유 (16 GB 초경량 프리셋 · Nano 8-bit + HY-MT 1.8B)** | **~1.78 GB** *(피크 ~1.96 GB, 표준 대비 51%↓)* |
| **외부 API 비용** | **0원 (100% 오프라인 실행)** |

### 실사용 라이브 앱 최적화 전/후 비교 (영상 재생 중 10초 실측)

Apple M4 (10코어 CPU · 32 GB RAM)에서 실제 영상 음성을 실시간 인식·번역하며 macOS `top` · `footprint`(`phys_footprint`) · `IOAccelerator` GPU 지표로 측정한 전/후 결과입니다.

| 실사용 지표 (10초 평균) | 최적화 전 (초기) | 최적화 후 (`32GB 고품질`) | 최적화 후 (`16GB 초경량`) | 초기 대비 개선 |
| :--- | :---: | :---: | :---: | :---: |
| **합산 실제 메모리 (`phys_footprint`)** | 3,642 MB | 3,603 MB | **1,987 MB** *(워커 1,877 MB)* | **-45.4%** |
| **Python MLX 워커 CPU** *(1코어=100%)* | 28.0% | 22.0% | **20.6%** *(10코어 대비 ~2.1%)* | **-26.4%** |
| **시스템 GPU 사용률** *(영상 재생 포함)* | 97.1% | 70.7% | **68.5%** | **-28.6%p** |
| **시스템 GPU 메모리 (`GPUInUse`) 평균 / 피크** | 6,224 MB / 7,889 MB | 2,842 MB / 4,204 MB | **1,874 MB / 2,863 MB** | **평균 -70% / 피크 -64%** |

주요 최적화 적용 내역:
- **순수 NumPy CPU Silero VAD (`0.162 ms/프레임`)**: 초당 31회 GPU 깨움과 MLX 멀티스레드 스케줄러 경합을 완전히 제거(기존 `mlx_audio` 대비 최대 오차 `7.08e-08`).
- **MLX Metal 캐시 상한 & 자동 절전**: Metal 버퍼 캐시를 `256 MB`(표준) / `128 MB`(절전)로 제한하고, 10초 무음 시 캐시 회수 · 30초 일시정지/3분 무음 시 번역 모델 자동 언로드.
- **16 GB 양자화 경량 프리셋**: 가중치 총합을 `3.02 GB` → **`1.51 GB`**(`Cohere Nano 8-bit` + `HY-MT 1.8B 4-bit`)로 절반 축소하고, 16 GB 이하 맥 자동 감지 및 상단 `⚙` 설정 팝오버 원클릭 전환 지원.
- **번역 품질 개선**: TranslateGemma KV 프리픽스 캐시의 이중 `<bos>` 버그 수정, VAD 문장 호흡 완화(`0.65s / 7.5s`) 및 종결 부호 기반 스마트 문장 병합 적용.

---

## 빠른 시작

### 요구 사항
- **Apple Silicon (arm64)** Mac · **macOS 15.0 이상**
- **Xcode Command Line Tools** (`swiftc`, 전체 Xcode 설치 불필요)
- **Python 3.12+** (`uv` 권장)

### 1. 저장소 클론 및 Python MLX 가상환경 구성
```bash
git clone https://github.com/TodLop/GhostSub.git
cd GhostSub
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e .
```

### 2. 로컬 모델 다운로드 (`~/Models`)
```bash
# 방법 A (16 GB 맥미니·맥북 추천 — 총 ~1.5 GB, HF 로그인 불필요):
.venv/bin/python scripts/setup_models.py --preset 16gb

# 방법 B (기기 RAM 자동 감지: 18 GB 이하 -> 16gb 프리셋, 이상 -> standard):
.venv/bin/python scripts/setup_models.py --preset auto

# 방법 C (고품질 TranslateGemma 4B — HF 로그인 및 Gemma 약관 동의 필요):
# 1) https://huggingface.co/google/translategemma-4b-it 에서 Gemma 라이선스 동의
# 2) 터미널에서 1회 로그인 후 다운로드:
.venv/bin/hf auth login
.venv/bin/python scripts/setup_models.py --preset standard --with-translate

# 설치된 모델 및 디스크 용량 확인:
.venv/bin/python scripts/setup_models.py --list
```
*(번역 모델을 설치하지 않아도 원문 실시간 자막 모드로 즉시 실행됩니다. 16 GB 이하 맥에서는 최초 실행 시 16 GB 프리셋이 자동 적용되며, 메뉴 바에서 원클릭으로 언제든 전환할 수 있습니다.)*

### 3. 네이티브 macOS 앱 빌드 및 설치
```bash
# 로컬 빌드 및 실행
./scripts/build_app.sh
open build/GhostSub.app

# 또는 빌드와 동시에 /Applications/GhostSub.app에 설치
./scripts/build_app.sh --install
open -a GhostSub
```

최초 실행 시 **시스템 오디오 녹음** 권한을 허용해 주세요:
`시스템 설정 > 개인정보 보호 및 보안 > 화면 및 시스템 오디오 녹음 > GhostSub` 허용 후 앱 재실행.

---

## 테스트 및 벤치마크

```bash
# 단위 테스트 실행
.venv/bin/python -m unittest discover -s tests -t . -v

# 로컬 오디오 파일로 실시간 지연·GPU 점유율 벤치마크 (ffmpeg 필요)
.venv/bin/python -m engine.worker --benchmark-audio path/to/sample.m4a --duration 15 --language ja
```

---

## 라이선스 및 모델 라이선스 구분

- **GhostSub 소스 코드**: [**MIT License**](LICENSE) 로 배포됩니다.
- **로컬 AI 모델 가중치**: **이 저장소에 포함되지 않으며**, 사용자가 Hugging Face에서 직접 다운로드합니다. 각 모델은 원본 제공자의 라이선스를 따릅니다:

| 모델 | 역할 | 원본 라이선스 |
| :--- | :--- | :--- |
| `mlx-community/silero-vad` | 음성 활동 감지 (VAD) | **MIT License** |
| `mlx-community/cohere-transcribe-2.0-nano-8bit` / `nano-bf16` / `2.0-bf16` | 음성 인식 (STT) | **Apache-2.0 License** |
| `mlx-community/translategemma-4b-it-4bit` (`google/translategemma-4b-it`) | 신경망 번역 (4B) | **Gemma Terms of Use** *(게이트 모델 · 사용자 직접 약관 동의 필요)* |
| `mlx-community/HY-MT1.5-1.8B-4bit` (`tencent/HY-MT1.5-1.8B`) | 초경량 번역 (1.8B) | **Tencent HY Community License / CC-BY-NC-ND 4.0** *(비상업적·지역 약관 확인 필요)* |
| `mlx-community/Qwen3-1.7B-4bit` (`Qwen/Qwen3-1.7B`) | 초경량 번역 대안 (1.7B) | **Apache-2.0 License** |
