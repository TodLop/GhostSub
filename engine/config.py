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
    prompt_style: str = ""

    def local_path(self, root: Path | None = None) -> Path:
        base = root if root is not None else get_models_root()
        return base / self.category / self.folder_name

    def is_ready(self, root: Path | None = None) -> bool:
        path = self.local_path(root)
        return path.is_dir() and any(path.iterdir())


def installed_model_keys(catalog: dict[str, ModelSpec], root: Path | None = None) -> list[str]:
    """Return catalog keys whose local directories are populated under ``root``."""
    return [key for key, spec in catalog.items() if spec.is_ready(root)]


VAD_SPEC = ModelSpec(
    key="silero-vad",
    category="audio",
    folder_name="silero-vad",
    hf_repo="mlx-community/silero-vad",
)

STT_CATALOG: dict[str, ModelSpec] = {
    "cohere-nano-8bit": ModelSpec(
        key="cohere-nano-8bit",
        category="stt",
        folder_name="cohere-transcribe-2.0-nano-8bit",
        hf_repo="mlx-community/cohere-transcribe-2.0-nano-8bit",
    ),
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
        prompt_style="translategemma",
    ),
    "hy-mt-1.8b": ModelSpec(
        key="hy-mt-1.8b",
        category="translate",
        folder_name="HY-MT1.5-1.8B-4bit",
        hf_repo="mlx-community/HY-MT1.5-1.8B-4bit",
        gated=False,
        prompt_style="hy-mt",
    ),
    "qwen3-1.7b": ModelSpec(
        key="qwen3-1.7b",
        category="translate",
        folder_name="Qwen3-1.7B-4bit",
        hf_repo="mlx-community/Qwen3-1.7B-4bit",
        gated=False,
        prompt_style="qwen3",
    ),
}

DEFAULT_STT_KEY = "cohere-nano"
DEFAULT_TRANSLATE_KEY = "translategemma-4b"
PRESET_16GB_STT_KEY = "cohere-nano-8bit"
PRESET_16GB_TRANSLATE_KEY = "hy-mt-1.8b"
LOW_MEMORY_THRESHOLD_GB = 18.0


@dataclass(frozen=True)
class HardwareDefaults:
    ram_gb: float
    preset: str
    stt_model: str
    translate_model: str
    profile: str


def get_system_memory_gb() -> float:
    """Return total physical RAM in GiB (overridable via GHOSTSUB_TOTAL_RAM_GB for testing)."""
    override = os.environ.get("GHOSTSUB_TOTAL_RAM_GB", "").strip()
    if override:
        try:
            val = float(override)
            if val > 0:
                return val
        except ValueError:
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return (pages * page_size) / (1024**3)
    except (ValueError, OSError, AttributeError):
        pass
    return 16.0


def recommend_hardware_defaults(ram_gb: float | None = None) -> HardwareDefaults:
    """Choose optimal default models and profile based on Apple Silicon unified memory."""
    mem = get_system_memory_gb() if ram_gb is None else float(ram_gb)
    if mem <= LOW_MEMORY_THRESHOLD_GB:
        return HardwareDefaults(
            ram_gb=round(mem, 1),
            preset="16gb",
            stt_model=PRESET_16GB_STT_KEY,
            translate_model=PRESET_16GB_TRANSLATE_KEY,
            profile="eco",
        )
    return HardwareDefaults(
        ram_gb=round(mem, 1),
        preset="standard",
        stt_model=DEFAULT_STT_KEY,
        translate_model=DEFAULT_TRANSLATE_KEY,
        profile="standard",
    )
