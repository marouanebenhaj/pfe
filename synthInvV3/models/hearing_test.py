"""
Hearing test — runs inference on all WAV files in testData/ and renders
the predicted parameters through Vital for each model.

Output:  SynthInv/testData/{model_name}/{original_filename}.wav

Usage:
    cd synthInvV3
    python -m models.hearing_test

    # Test a single model only
    python -m models.hearing_test --models convnext-tiny-v2

    # Skip rendering (just print predicted parameters)
    python -m models.hearing_test --no_render
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import torch

# ── Path setup ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT    = PROJECT_ROOT.parent

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "data_pipeline"))

from models.inference import (
    run_inference,
    render_with_vital,
    load_mel_stats,
    _DEVICE,
)
from config.file_paths        import CHECKPOINTS_DIR
from config.parameters_config import NORMALIZATION_CONFIG

TESTDATA_DIR   = REPO_ROOT / "testData"
DEFAULT_MODELS = ["convnext-tiny-v2", "ast-small-v2"]


# ── Helpers ───────────────────────────────────────────────────────────────────

def extract_midi(filename: str) -> int:
    """Extract MIDI note number from filename, e.g. 'bass_note36.wav' -> 36."""
    m = re.search(r'_note(\d+)', filename)
    if not m:
        raise ValueError(
            f"Cannot extract MIDI note from filename '{filename}'. "
            "Expected pattern: <name>_note<number>.wav"
        )
    return int(m.group(1))


def print_params(params: dict) -> None:
    for name, value in params.items():
        tag = " [discrete]" if isinstance(value, str) else ""
        print(f"    {name:<35}: {value}{tag}")


def save_params_txt(params: dict, wav_name: str, midi_note: int, out_path: Path) -> None:
    lines = [
        f"File : {wav_name}",
        f"MIDI : {midi_note}",
        "-" * 50,
    ]
    for name, value in params.items():
        tag = " [discrete]" if isinstance(value, str) else ""
        lines.append(f"  {name:<35}: {value}{tag}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"    -> Params saved: {out_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def run_hearing_test(models: list[str], render: bool = True) -> None:
    wav_files = sorted(TESTDATA_DIR.glob("*.wav"))
    if not wav_files:
        print(f"No WAV files found in {TESTDATA_DIR}")
        return

    print(f"Test files ({len(wav_files)}): {[f.name for f in wav_files]}")
    print(f"Models:     {models}")
    print(f"Device:     {_DEVICE}")

    # Load mel stats once (shared across all models)
    print("\nLoading mel Z-score stats (split_0)...")
    mel_stats = load_mel_stats(split_idx=0)

    for model_name in models:
        ckpt_path = CHECKPOINTS_DIR / model_name / f"best_{model_name}.pt"
        if not ckpt_path.exists():
            print(f"\n[SKIP] {model_name} — checkpoint not found: {ckpt_path}")
            continue

        print(f"\n{'='*62}")
        print(f"  Model: {model_name}")
        print(f"{'='*62}")

        for wav_path in wav_files:
            print(f"\n  [{wav_path.name}]")

            try:
                midi_note = extract_midi(wav_path.name)
                print(f"    MIDI note: {midi_note}")

                params = run_inference(
                    wav_path   = wav_path,
                    model_name = model_name,
                    split_idx  = 0,
                    midi_note  = midi_note,
                    multiscale = True,
                )

                print_params(params)

                txt_path = TESTDATA_DIR / model_name / (wav_path.stem + "_params.txt")
                save_params_txt(params, wav_path.name, midi_note, txt_path)

                if render:
                    out_path = TESTDATA_DIR / model_name / wav_path.name
                    ok = render_with_vital(params, midi_note, out_path)
                    if not ok:
                        print(f"    [WARNING] Render failed for {wav_path.name}")

            except Exception as e:
                print(f"    [ERROR] {e}")
                import traceback
                traceback.print_exc()

    print(f"\n{'='*62}")
    print(f"  Done. Results saved in: {TESTDATA_DIR}/{{model_name}}/")
    print(f"{'='*62}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hearing test — run inference on testData/ and render via Vital")
    p.add_argument("--models",    nargs="+", default=DEFAULT_MODELS,
                   help=f"Model names to evaluate (default: {DEFAULT_MODELS})")
    p.add_argument("--no_render", action="store_true",
                   help="Skip Vital rendering — only print predicted parameters")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_hearing_test(models=args.models, render=not args.no_render)
