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
    PRESET_16GB_STT_KEY,
    PRESET_16GB_TRANSLATE_KEY,
    STT_CATALOG,
    TRANSLATE_CATALOG,
    VAD_SPEC,
    ModelSpec,
    get_models_root,
    recommend_hardware_defaults,
)


def _dir_size_mb(path: Path) -> float:
    if not path.is_dir():
        return 0.0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total / (1024 * 1024)


def print_catalog_status(models_root: Path) -> None:
    print(f"Shared models root: {models_root}\n")
    for title, specs in (
        ("VAD", [VAD_SPEC]),
        ("STT", list(STT_CATALOG.values())),
        ("Translate", list(TRANSLATE_CATALOG.values())),
    ):
        print(f"[{title}]")
        for spec in specs:
            ready = spec.is_ready(models_root)
            path = spec.local_path(models_root)
            size_str = f"{_dir_size_mb(path):.0f} MB" if ready else "-"
            status = "INSTALLED" if ready else "missing"
            gated_note = " (gated)" if spec.gated else ""
            print(f"  - {spec.key:18s} {status:10s} {size_str:>8s}  {spec.hf_repo}{gated_note}")
        print()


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
    parser.add_argument(
        "--preset",
        choices=("auto", "standard", "16gb"),
        default=None,
        help="Preset: 'auto' detects Mac RAM (<=18GB -> 16gb, >18GB -> standard); '16gb' downloads Nano 8-bit + HY-MT 1.8B (~1.5 GB)",
    )
    parser.add_argument("--stt", default=None, choices=list(STT_CATALOG.keys()))
    parser.add_argument("--with-translate", action="store_true", help="Also download the selected translation model")
    parser.add_argument("--translate", default=None, choices=list(TRANSLATE_CATALOG.keys()))
    parser.add_argument("--list", action="store_true", help="List installed and available models under ~/Models")
    parser.add_argument("--force", action="store_true", help="Re-download even if directory is non-empty")
    args = parser.parse_args()

    models_root = get_models_root()
    os.environ.setdefault("HF_HOME", str(models_root / ".cache"))
    hw = recommend_hardware_defaults()

    if args.list:
        print(f"Detected system RAM: {hw.ram_gb:.0f} GB (recommended preset: {hw.preset})")
        print_catalog_status(models_root)
        return

    effective_preset = args.preset
    if effective_preset == "auto":
        effective_preset = hw.preset
        print(
            f"[AUTO] Detected {hw.ram_gb:.0f} GB RAM -> using '{effective_preset}' preset "
            f"(STT={hw.stt_model}, Translate={hw.translate_model})"
        )

    if effective_preset == "16gb":
        stt_key = args.stt or PRESET_16GB_STT_KEY
        tr_key = args.translate or PRESET_16GB_TRANSLATE_KEY
        want_translate = True
    elif effective_preset == "standard":
        stt_key = args.stt or DEFAULT_STT_KEY
        tr_key = args.translate or DEFAULT_TRANSLATE_KEY
        want_translate = args.with_translate
    else:
        stt_key = args.stt or hw.stt_model
        tr_key = args.translate or hw.translate_model
        want_translate = args.with_translate
        if args.stt is None and hw.preset == "16gb":
            print(f"[AUTO] Detected {hw.ram_gb:.0f} GB RAM -> selecting 16GB-friendly STT '{stt_key}'")

    print(f"Shared models root: {models_root}")

    download_spec(VAD_SPEC, models_root, force=args.force)
    download_spec(STT_CATALOG[stt_key], models_root, force=args.force)

    if want_translate:
        download_spec(TRANSLATE_CATALOG[tr_key], models_root, force=args.force)
    else:
        tr = TRANSLATE_CATALOG[tr_key]
        status = (
            "INSTALLED"
            if tr.is_ready(models_root)
            else f"NOT INSTALLED (run with --preset 16gb or --with-translate --translate {tr.key})"
        )
        print(f"[INFO] Translate model ({tr.key}): {status}")


if __name__ == "__main__":
    main()
