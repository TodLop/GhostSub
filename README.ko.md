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
- **100턴 스크롤 과거 기록 (완전 일회성)**: 트랙패드·마우스 휠로 위로 올려 최근 100턴까지의 번역·원문을 다시 읽을 수 있습니다(위로 스크롤 시 자동 스크롤 일시정지 + `↓ 최신` 복귀 버튼). 자막은 **100% 메모리에만 보관**되며 디스크에 절대 저장되지 않습니다.
- **자유로운 로컬 MLX 모델 교체 (`~/Models`)**: UI나 오디오 캡처 코드를 건드리지 않고 STT·번역 모델을 마음대로 갈아끼울 수 있습니다. 모든 모델은 공유 허브(`~/Models`, 환경변수 `AI_MODELS_DIR`)에서 읽어 다른 로컬 AI 프로젝트와 중복 저장 없이 공유합니다.
- **팬리스 MacBook Air 최적화**: `Silero VAD`가 무음·BGM 구간에서 GPU를 완전히 재우고, KV 프롬프트 프리픽스 캐싱 + 토큰 스트리밍으로 발열과 지연을 최소화합니다.

---

## 자유로운 모델 교체 구조 (Pluggable MLX)

GhostSub은 **오디오 캡처(Swift)** · **VAD(`Silero VAD`)** · **STT(`mlx-audio`)** · **번역(`mlx-lm`)** 이 완전히 분리되어 있습니다. 상단 메뉴바에서 모델을 즉시 전환하거나, [`engine/config.py`](engine/config.py)에 원하는 MLX 모델을 몇 줄만 추가해 바로 사용할 수 있습니다.

```text
~/Models/                         # 중앙 로컬 모델 허브 (AI_MODELS_DIR로 경로 변경 가능)
├── audio/
│   └── silero-vad/               # ~2 MB  · 무음/BGM 필터링 (미발화 시 GPU 휴식)
├── stt/
│   ├── cohere-transcribe-2.0-nano-bf16/   # ~940 MB · 기본 초경량 STT
│   └── cohere-transcribe-2.0-bf16/        # ~4.0 GB · 고정밀 2B 옵션 (메뉴바에서 실시간 전환)
└── translate/
    └── translategemma-4b-it-4bit/         # ~2.1 GB · 기본 번역 모델 (ON/OFF 토글 · 끄면 즉시 메모리 해제)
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
| **통합 메모리 점유 (STT + 번역)** | **~3.5 GB** *(STT 단독 시 ~1.1 GB)* |
| **외부 API 비용** | **0원 (100% 오프라인 실행)** |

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
# 필수: Silero VAD (2 MB) + Cohere Transcribe 2.0 Nano (~940 MB)
.venv/bin/python scripts/setup_models.py

# 선택 (실시간 번역용): TranslateGemma 4B 4-bit (~2.1 GB)
# 1) https://huggingface.co/google/translategemma-4b-it 에서 Gemma 라이선스 동의
# 2) 터미널에서 1회 로그인 후 다운로드:
.venv/bin/hf auth login
.venv/bin/python scripts/setup_models.py --with-translate
```
*(번역 모델을 설치하지 않아도 원문 실시간 자막 모드로 즉시 실행됩니다.)*

### 3. 네이티브 macOS 앱 빌드 및 실행
```bash
./scripts/build_app.sh
open build/GhostSub.app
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
| `mlx-community/cohere-transcribe-2.0-nano-bf16` / `2.0-bf16` | 음성 인식 (STT) | **Apache-2.0 License** |
| `mlx-community/translategemma-4b-it-4bit` (`google/translategemma-4b-it`) | 신경망 번역 | **Gemma Terms of Use** *(게이트 모델 · 사용자 직접 약관 동의 필요)* |
