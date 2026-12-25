"""Central ~/Models path resolution and pluggable model catalog for GhostSub."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

SAMPLE_RATE = 16000


def get_models_root() -> Path:
    """Return the shared local AI models directory (default: ~/Models)."""
    raw = os.environ.get("AI_MODELS_DIR", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return (Path.home() / "Models").resolve()


@dataclass(frozen=True)
class ModelSpec:
    key: str
    category: str
    folder_name: str
    hf_repo: str
    gated: bool = False

    def local_path(self, root: Path | None = None) -> Path:
        base = root if root is not None else get_models_root()
        return base / self.category / self.folder_name

    def is_ready(self, root: Path | None = None) -> bool:
        path = self.local_path(root)
        return path.is_dir() and any(path.iterdir())


VAD_SPEC = ModelSpec(
    key="silero-vad",
    category="audio",
    folder_name="silero-vad",
    hf_repo="mlx-community/silero-vad",
)

STT_CATALOG: dict[str, ModelSpec] = {
    "cohere-nano": ModelSpec(
        key="cohere-nano",
        category="stt",
        folder_name="cohere-transcribe-2.0-nano-bf16",
        hf_repo="mlx-community/cohere-transcribe-2.0-nano-bf16",
    ),
    "cohere-2b": ModelSpec(
        key="cohere-2b",
        category="stt",
        folder_name="cohere-transcribe-2.0-bf16",
        hf_repo="mlx-community/cohere-transcribe-2.0-bf16",
    ),
}

TRANSLATE_CATALOG: dict[str, ModelSpec] = {
    "translategemma-4b": ModelSpec(
        key="translategemma-4b",
        category="translate",
        folder_name="translategemma-4b-it-4bit",
        hf_repo="mlx-community/translategemma-4b-it-4bit",
        gated=True,
    ),
}

DEFAULT_STT_KEY = "cohere-nano"
DEFAULT_TRANSLATE_KEY = "translategemma-4b"
