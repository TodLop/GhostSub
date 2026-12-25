# GhostSub 작업 지침 (AI 에이전트 프로토콜)

## 목적
Apple Silicon macOS에서 가상 오디오 드라이버(BlackHole 등) 없이 시스템 사운드를 실시간 캡처하고, 교체 가능한(Pluggable) 로컬 MLX 모델(`Silero VAD` + `Cohere Transcribe 2.0 Nano` + `TranslateGemma 4B 4-bit`)로 인식·번역하여 비간섭(클릭 통과 잠금 지원) 플로팅 자막 바에 출력하는 100% 로컬 오픈소스 앱이다.

- 로컬 모델 가중치는 저장소에 포함하지 않고 중앙 모델 폴더(`~/Models/`, 환경변수 `AI_MODELS_DIR`로 변경 가능)에서 읽는다.
- 추론 워커(`engine/worker.py`)는 기본 오프라인 실행(`HF_HUB_OFFLINE=1`)이며, 다운로드만 `scripts/setup_models.py`에서 수행한다.

## 주요 명령
```bash
# 1) 모델 다운로드 (Nano STT + VAD, 번역 모델은 HF 로그인 후 --with-translate)
.venv/bin/python scripts/setup_models.py
.venv/bin/python scripts/setup_models.py --with-translate

# 2) 네이티브 macOS 앱 빌드 (Swift 6, Xcode 불필요)
./scripts/build_app.sh

# 3) 앱 실행
open build/GhostSub.app

# 4) 단위 테스트
.venv/bin/python -m unittest discover -s tests -t . -v

# 5) 프로모션 애니메이션(MP4/GIF) 렌더링
python3 promo/render.py --lang ko --out promo/ghostsub-ko.mp4 --gif promo/demo.gif
python3 promo/render.py --lang en --out promo/ghostsub-en.mp4
```
