#!/usr/bin/env python3
"""Download GhostSub MLX models directly into the shared ~/Models hub."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from engine.config import (  # noqa: E402
    DEFAULT_STT_KEY,
    DEFAULT_TRANSLATE_KEY,
    STT_CATALOG,
    TRANSLATE_CATALOG,
    VAD_SPEC,
    ModelSpec,
    get_models_root,
)


def download_spec(spec: ModelSpec, models_root: Path, force: bool = False) -> Path:
    target = spec.local_path(models_root)
    if spec.is_ready(models_root) and not force:
        print(f"[SKIP] {spec.key} already installed at {target}")
        return target

    from huggingface_hub import snapshot_download
    from huggingface_hub.utils import GatedRepoError, HfHubHTTPError

    target.mkdir(parents=True, exist_ok=True)
    print(f"[DOWN] {spec.hf_repo} -> {target}")
    try:
        snapshot_download(repo_id=spec.hf_repo, local_dir=str(target))
    except (GatedRepoError, HfHubHTTPError) as exc:
        if spec.gated and ("401" in str(exc) or "403" in str(exc) or isinstance(exc, GatedRepoError)):
            print(
                f"\n[AUTH REQUIRED] {spec.hf_repo} is a gated Google Gemma model.\n"
                "1. Accept license at https://huggingface.co/google/translategemma-4b-it\n"
                "2. Authenticate once in your terminal:\n"
                "   .venv/bin/hf auth login\n"
                "3. Re-run:\n"
                "   .venv/bin/python scripts/setup_models.py --with-translate\n",
                file=sys.stderr,
            )
            sys.exit(2)
        raise
    print(f"[OK]   {spec.key} ready at {target}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Download GhostSub models into ~/Models")
    parser.add_argument("--stt", default=DEFAULT_STT_KEY, choices=list(STT_CATALOG.keys()))
    parser.add_argument("--with-translate", action="store_true", help="Also download TranslateGemma 4B 4-bit")
    parser.add_argument("--translate", default=DEFAULT_TRANSLATE_KEY, choices=list(TRANSLATE_CATALOG.keys()))
    parser.add_argument("--force", action="store_true", help="Re-download even if directory is non-empty")
    args = parser.parse_args()

    models_root = get_models_root()
    os.environ.setdefault("HF_HOME", str(models_root / ".cache"))
    print(f"Shared models root: {models_root}")

    download_spec(VAD_SPEC, models_root, force=args.force)
    download_spec(STT_CATALOG[args.stt], models_root, force=args.force)

    if args.with_translate:
        download_spec(TRANSLATE_CATALOG[args.translate], models_root, force=args.force)
    else:
        tr = TRANSLATE_CATALOG[args.translate]
        status = "INSTALLED" if tr.is_ready(models_root) else "NOT INSTALLED (run with --with-translate after HF login)"
        print(f"[INFO] Translate model ({tr.key}): {status}")


if __name__ == "__main__":
    main()
