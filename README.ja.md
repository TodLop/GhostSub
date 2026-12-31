<p align="center">
  <img src="promo/logo.jpg" width="260" alt="GhostSub ロゴ">
</p>

<h1 align="center">GhostSub</h1>

<p align="center">
  <strong>幽霊のように静かに、フクロウのように鋭く。</strong><br>
  Apple Silicon MLX で動作する 100% ローカル・非干渉 macOS リアルタイムシステム音声字幕＆翻訳オーバーレイ
</p>

<p align="center">
  <a href="README.md">English</a> ·
  <a href="README.ko.md">한국어</a> ·
  <a href="README.ja.md"><strong>日本語</strong></a>
</p>

---

![GhostSub アニメーションデモ](promo/demo.gif)

> 紹介アニメーション動画（画面録画ではなくヘッドレス Chrome による決定論的レンダリング）:
> [日本語](promo/ghostsub-ja.mp4) · [English](promo/ghostsub-en.mp4) · [한국어](promo/ghostsub-ko.mp4)
> 内容を編集する場合は `promo/promo.html` を修正し、`python3 promo/render.py --lang ja --out promo/ghostsub-ja.mp4` を実行してください。

## 主な特徴

- **仮想オーディオドライバ不要（BlackHole 不要）**: macOS ネイティブの **Core Audio Process Tap**（`AudioHardwareCreateProcessTap`）とロックフリーリングバッファにより、YouTube・ラジオ・ブラウザの音声を直接キャプチャします。
- **非干渉フローティング字幕バー**: ネイティブ Swift `NSPanel` 製で、フルスクリーン動画の上にも美しく表示。自由なドラッグ移動・リサイズ、ホバー時のみ現れるスリムツールバー（左上の `✕` 終了ボタン含む）を備えています。
- **クリック透過ロック（`🔓 → 🔒`）**: ロックを有効にすると字幕バー背面の再生バーやボタンをそのままクリックでき、右上に残る小さなオレンジ色の `🔒` ボタンからその場で即座にロック解除できます。
- **1行だけ留める（`📌`）**: 字幕をクリックすると、その行だけが原文と翻訳を並べて上に残り、下ではライブ字幕がそのまま流れ続けます。ピンか同じ行をもう一度クリックすると外れます。話の途中で留めても残りの文と翻訳が後から埋まり、クリック透過ロック中はメニューバーの「지금 자막 붙잡아두기」から留められます。
- **100ターン・スクロール履歴（完全メモリ一時保持）**: トラックパッド／ホイールで上へスクロールして過去100ターン分の原文・翻訳を見返せます（上スクロール時は自動追従を一時停止、`↓ 最新` ボタンで即復帰）。字幕はディスクに一切保存されません。
- **自由に差し替え可能なローカル MLX モデル（`~/Models`）**: UI や音声キャプチャを変更せず、STT・翻訳モデルを自在に切り替え可能。共有ディレクトリ（`~/Models`、環境変数 `AI_MODELS_DIR`）から読み込むため、他のローカル AI プロジェクトと重複なく共有できます。
- **16 GB Mac mini・ファンレス MacBook 最適化**: `Silero VAD` を純粋 NumPy CPU（`0.162 ms/フレーム`）に完全分離して無音時の GPU 起動と MLX スレッド競合を解消。MLX Metal キャッシュ上限・一時停止／無音時の自動スリープ解放・**16 GB 超軽量プリセット**（`Nano 8-bit` + `HY-MT 1.8B`）により動作時メモリを **約 1.9 GB** に抑えます。

---

## プラガブルなローカル MLX モデル構成

GhostSub は **音声キャプチャ（Swift）**・**VAD（`Silero VAD`）**・**STT（`mlx-audio`）**・**翻訳（`mlx-lm`）** が疎結合になっています。メニューバーからのリアルタイム切替や、[`engine/config.py`](engine/config.py) へのモデル追加だけで好みの MLX モデルを自由に組み込めます。

```text
~/Models/                         # 共有ローカルモデルハブ（AI_MODELS_DIR で変更可能）
├── audio/
│   └── silero-vad/               # ~2 MB   ・無音/BGM フィルタリング（CPU 実行・非発話時は GPU 休止）
├── stt/
│   ├── cohere-transcribe-2.0-nano-8bit/   # ~542 MB・16 GB Mac 推奨 超軽量 8-bit STT
│   ├── cohere-transcribe-2.0-nano-bf16/   # ~899 MB・標準 BF16 高速 STT
│   └── cohere-transcribe-2.0-bf16/        # ~4.0 GB・高精度 2B オプション（即時切替対応）
└── translate/
    ├── HY-MT1.5-1.8B-4bit/                # ~970 MB・16 GB 超軽量翻訳専用モデル（ログイン不要）
    ├── Qwen3-1.7B-4bit/                   # ~1.0 GB・Apache-2.0 超軽量代替（ログイン不要）
    └── translategemma-4b-it-4bit/         # ~2.1 GB・高品質 4B 翻訳モデル（ゲート・OFF で即解放）
```

### モデルの差し替え・追加方法
1. [`engine/config.py`](engine/config.py) の `STT_CATALOG` または `TRANSLATE_CATALOG` にフォルダ名と Hugging Face リポジトリ ID を追記します（例: `Qwen3-ASR`、4-bit 量子化 STT、別の軽量 MLX 翻訳モデルなど）。
2. `scripts/setup_models.py` でダウンロードするか、既存のローカルモデルフォルダを `~/Models/<カテゴリ>/` へシンボリックリンクします。
3. フローティングバーで **翻訳 OFF** にすると翻訳モデルを即座にアンロードして Metal キャッシュ（`mx.clear_cache()`）を解放し、メモリ使用量を **約 1.2 GB 以下** に抑えられます。

---

## 実測パフォーマンス（Apple M4・32 GB・ファンレス MacBook Air）

連続する日本語ラジオ音声 15 秒での実測値（`cohere-transcribe-2.0-nano-bf16` + `translategemma-4b-it-4bit`、KV プレフィックスキャッシュ＋`stream_generate`＋動的 `max_tokens`）:

| 指標 | 実測値 |
| :--- | :---: |
| **STT 平均 / 最大レイテンシ** | **105 ms** / 204 ms |
| **翻訳 初回トークン表示（TTFT）** | **176 – 288 ms** |
| **翻訳 完了平均 / 最大レイテンシ** | **558 ms** / 750 ms |
| **MLX GPU 稼働率（連続発話時）** | **39.1%** *(5.86s 計算 / 15.0s 音声)* |
| **ユニファイドメモリ使用量（32 GB 標準プリセット）** | **約 3.6 GB** *(STT 単体・自動スリープ時 約 1.1 GB)* |
| **ユニファイドメモリ使用量（16 GB プリセット・Nano 8-bit + HY-MT 1.8B）** | **約 1.78 GB** *(ピーク 約 1.96 GB、標準比 51%↓)* |
| **クラウド / API コスト** | **0 円（100% オフライン）** |

### 実アプリ動作時の最適化ビフォー／アフター（動画再生中 10 秒実測）

Apple M4（10コア CPU・32 GB RAM）で実際の動画音声をリアルタイム字幕・翻訳しながら macOS `top`・`footprint`（`phys_footprint`）・`IOAccelerator` GPU 統計で計測した結果です。

| 実測指標（10秒平均） | 最適化前（初期） | 最適化後（`32GB 高品質`） | 最適化後（`16GB 超軽量`） | 初期比での改善 |
| :--- | :---: | :---: | :---: | :---: |
| **合計物理メモリ（`phys_footprint`）** | 3,642 MB | 3,603 MB | **1,987 MB** *(ワーカー 1,877 MB)* | **-45.4%** |
| **Python MLX ワーカー CPU** *(1コア=100%)* | 28.0% | 22.0% | **20.6%** *(10コア比 約 2.1%)* | **-26.4%** |
| **システム GPU 使用率** *(動画再生含む)* | 97.1% | 70.7% | **68.5%** | **-28.6%p** |
| **システム GPU メモリ（`GPUInUse`）平均 / ピーク** | 6,224 MB / 7,889 MB | 2,842 MB / 4,204 MB | **1,874 MB / 2,863 MB** | **平均 -70% / ピーク -64%** |

主な最適化ポイント:
- **純粋 NumPy CPU Silero VAD（`0.162 ms/フレーム`）**: 秒間 31 回の GPU 起動と MLX マルチスレッド競合を完全解消（`mlx_audio` との最大誤差 `7.08e-08`）。
- **MLX Metal キャッシュ上限＆自動スリープ**: Metal キャッシュを `256 MB`（標準）/ `128 MB`（省電力）に制限し、10 秒無音でキャッシュ回収、30 秒一時停止または 3 分無音で翻訳モデルを自動アンロード。
- **16 GB 量子化軽量プリセット**: モデル容量を `3.02 GB` → **`1.51 GB`**（`Cohere Nano 8-bit` + `HY-MT 1.8B 4-bit`）へ半減し、16 GB 以下 Mac の自動判定および上部 `⚙` 設定ポップオーバーからのワンクリック切替に対応。
- **翻訳精度の改善**: TranslateGemma KV プレフィックスキャッシュの二重 `<bos>` バグ修正、VAD 文区切り緩和（`0.65s / 7.5s`）、句読点ベースのスマート文結合を導入。

---

## クイックスタート

### 動作環境
- **Apple Silicon (arm64)** Mac・**macOS 15.0 以降**
- **Xcode Command Line Tools**（`swiftc`、Xcode 本体は不要）
- **Python 3.12+**（`uv` 推奨）

### 1. クローン＆Python MLX 環境構築
```bash
git clone https://github.com/TodLop/GhostSub.git
cd GhostSub
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -e .
```

### 2. ローカルモデルのダウンロード（`~/Models`）
```bash
# 方法 A（16 GB Mac mini / MacBook 推奨 — 合計 ~1.5 GB、HF ログイン不要）:
.venv/bin/python scripts/setup_models.py --preset 16gb

# 方法 B（Mac の RAM を自動判定: 18 GB 以下 -> 16gb、以上 -> standard）:
.venv/bin/python scripts/setup_models.py --preset auto

# 方法 C（高品質 TranslateGemma 4B — HF ログイン＆Gemma 規約同意が必要）:
# 1) https://huggingface.co/google/translategemma-4b-it で Gemma 利用規約に同意
# 2) 初回ログイン後にダウンロード:
.venv/bin/hf auth login
.venv/bin/python scripts/setup_models.py --preset standard --with-translate

# インストール済みモデル一覧と容量を確認:
.venv/bin/python scripts/setup_models.py --list
```
*（翻訳モデルを入れなくても原文リアルタイム字幕モードで動作します。16 GB 以下の Mac では初回起動時に 16 GB プリセットが自動選択され、メニューバーからワンクリックで切替可能です。）*

### 3. ネイティブ macOS アプリのビルド＆インストール
```bash
# ローカルビルド＆起動
./scripts/build_app.sh
open build/GhostSub.app

# または /Applications/GhostSub.app へ直接インストール
./scripts/build_app.sh --install
open -a GhostSub
```

初回起動時に **システムオーディオ録音** 権限を許可してください:
`システム設定 > プライバシーとセキュリティ > 画面収録とシステムオーディオ録音 > GhostSub` を有効にした後、アプリを再起動します。

---

## テスト＆ベンチマーク

```bash
# ユニットテスト
.venv/bin/python -m unittest discover -s tests -t . -v

# ローカル音声ファイルでのリアルタイム遅延・GPU 稼働率ベンチマーク（ffmpeg が必要）
.venv/bin/python -m engine.worker --benchmark-audio path/to/sample.m4a --duration 15 --language ja
```

---

## ライセンスとモデルの権利表記

- **GhostSub ソースコード**: [**MIT License**](LICENSE) の下で公開されています。
- **ローカル AI モデルの重みファイル**: **本リポジトリには含まれません。** ユーザーが Hugging Face から直接ダウンロードする仕組みであり、各モデルは配布元のライセンスに従います:

| モデル | 役割 | 配布元ライセンス |
| :--- | :--- | :--- |
| `mlx-community/silero-vad` | 音声区間検出 (VAD) | **MIT License** |
| `mlx-community/cohere-transcribe-2.0-nano-8bit` / `nano-bf16` / `2.0-bf16` | 音声認識 (STT) | **Apache-2.0 License** |
| `mlx-community/translategemma-4b-it-4bit` (`google/translategemma-4b-it`) | ニューラル翻訳 (4B) | **Gemma Terms of Use** *(ゲートモデル・ユーザーによる同意が必要)* |
| `mlx-community/HY-MT1.5-1.8B-4bit` (`tencent/HY-MT1.5-1.8B`) | 超軽量翻訳 (1.8B) | **Tencent HY Community License / CC-BY-NC-ND 4.0** *(非商用・地域規約あり)* |
| `mlx-community/Qwen3-1.7B-4bit` (`Qwen/Qwen3-1.7B`) | 超軽量翻訳代替 (1.7B) | **Apache-2.0 License** |
