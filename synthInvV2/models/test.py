"""
synthInvV2 evaluation script.

Two-tier evaluation:
  Tier 1 — Full test set (all 5 splits): MAE per parameter + mean±std
  Tier 2 — MSS on a random subset via Vital VST:
              predicted params → Vital render → MSS vs original audio
              at FFT sizes 512 / 2048 / 8192
              Controlled by --mss_subset N (default 100, 0 = skip)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# ── Path setup ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "data_pipeline"))

from models.models import build_model, get_param_order, PRESETS
from models.train import (
    MultiScaleMelDataset,
    evaluate,
    get_collate_fn,
)
from config.file_paths import SPLITS_DIR, CHECKPOINTS_DIR
from config.vital_config import VITAL_VST3_PLUGIN_PATH, VITAL_PRESET_FILE_PATH, MIDI_INFO
from config.parameters_config import NORMALIZATION_CONFIG

# ── Parameter denormalization ─────────────────────────────────────────────────
import math

_EPS_TIME = 1e-4

def denormalize_param(name: str, value_norm: float) -> float:
    cfg  = NORMALIZATION_CONFIG["parameters"][name]
    xmin = float(cfg["min"])
    xmax = float(cfg["max"])
    if cfg.get("scale") == "log10":
        zmin = math.log10(max(xmin, _EPS_TIME))
        zmax = math.log10(max(xmax, _EPS_TIME))
        z    = value_norm * (zmax - zmin) + zmin
        return float(10 ** z)
    return float(value_norm * (xmax - xmin) + xmin)


def denormalize_params(predicted_norm: List[float], param_order: List[str]) -> Dict[str, float]:
    return {name: denormalize_param(name, v) for name, v in zip(param_order, predicted_norm)}


# ── MSS computation ───────────────────────────────────────────────────────────

def mss_loss(
    audio_a: np.ndarray,
    audio_b: np.ndarray,
    fft_sizes: Tuple[int, ...] = (2048, 1024, 512, 256, 128),
) -> Dict[str, float]:
    """
    Multi-Scale Spectral loss between two mono audio arrays.

    Per scale combines:
      - Spectral convergence (Frobenius norm of diff / norm of reference)
      - Log-magnitude L1 (perceptual loudness distance)

    Formula from pfeNewMels/newModels/resynthesis_eval.py.
    """
    import librosa
    min_len = min(len(audio_a), len(audio_b))
    a = audio_a[:min_len]
    b = audio_b[:min_len]

    total = 0.0
    results: Dict[str, float] = {}
    for n_fft in fft_sizes:
        hop  = n_fft // 4
        S_a  = np.abs(librosa.stft(a, n_fft=n_fft, hop_length=hop))
        S_b  = np.abs(librosa.stft(b, n_fft=n_fft, hop_length=hop))
        sc   = np.linalg.norm(S_a - S_b, "fro") / (np.linalg.norm(S_a, "fro") + 1e-8)
        lm   = float(np.mean(np.abs(np.log(S_a + 1e-7) - np.log(S_b + 1e-7))))
        val  = float(sc) + lm
        results[f"mss_fft{n_fft}"] = val
        total += val

    results["mss_avg"] = total / len(fft_sizes)
    return results


# ── Vital rendering helper ────────────────────────────────────────────────────

def render_with_vital(
    param_dict: Dict[str, float],
    midi_note: int,
) -> Optional[np.ndarray]:
    """
    Render audio from predicted synthesizer parameters using Vital VST.
    Returns mono float32 array at MIDI_INFO sample rate, or None on failure.
    """
    try:
        from pedalboard import load_plugin
        from mido import Message

        sr       = MIDI_INFO["SAMPLE_RATE"]
        duration = MIDI_INFO["DURATION_SECONDS"]
        velocity = MIDI_INFO["VELOCITY"]
        buf_size = MIDI_INFO["BUFFER_SIZE"]

        plugin = load_plugin(str(VITAL_VST3_PLUGIN_PATH))
        plugin.load_preset(str(VITAL_PRESET_FILE_PATH))

        for param_name, param_value in param_dict.items():
            try:
                setattr(plugin, param_name, param_value)
            except (AttributeError, Exception):
                pass  # Skip unknown/inapplicable params

        msgs = [
            Message("note_on",  note=midi_note, velocity=velocity, time=0),
            Message("note_off", note=midi_note, velocity=0,        time=duration),
        ]
        audio = plugin(
            midi_messages=msgs,
            duration=duration,
            sample_rate=sr,
            num_channels=2,
            buffer_size=buf_size,
        )
        del plugin
        # Mix to mono, float32
        return audio.mean(axis=0).astype(np.float32)
    except Exception as e:
        print(f"  [Vital render error] {e}")
        return None


# ── MSS subset evaluation ─────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_mss_subset(
    model: nn.Module,
    test_rows: List[Dict[str, Any]],
    param_order: List[str],
    device: torch.device,
    model_name: str,
    multiscale: bool,
    n_subset: int,
    seed: int = 42,
) -> Optional[Dict[str, float]]:
    """
    Randomly sample n_subset rows, predict params, render via Vital, compute MSS.
    Returns dict with per-scale and average MSS, or None if Vital unavailable.
    """
    import librosa

    rng = random.Random(seed)
    subset = rng.sample(test_rows, min(n_subset, len(test_rows)))

    sr = MIDI_INFO["SAMPLE_RATE"]
    all_results: List[Dict[str, float]] = []

    model.eval()
    print(f"\n  Running MSS evaluation on {len(subset)} samples (Vital render)...")

    for i, row in enumerate(subset):
        try:
            # Load the original audio
            orig_audio_path = Path(row.get("audio_file_path", ""))
            if not orig_audio_path.exists():
                continue

            orig_audio, _ = librosa.load(str(orig_audio_path), sr=sr, mono=True)
            midi_note = int(row.get("midi_note", 60))

            # Build input tensor for the model
            root = PROJECT_ROOT / "data_pipeline"
            if multiscale:
                fine   = np.load(_resolve_path(row["spec_fine_norm_path"],   root)).astype(np.float32)
                mid    = np.load(_resolve_path(row["spec_mid_norm_path"],    root)).astype(np.float32)
                coarse = np.load(_resolve_path(row["spec_coarse_norm_path"], root)).astype(np.float32)

                is_pretrained = "convnext" in model_name or "ast" in model_name
                if is_pretrained:
                    target_T = 224
                    def _pc(arr, T=target_T):
                        t = torch.from_numpy(arr).unsqueeze(0)
                        if t.shape[-1] < T:
                            t = torch.nn.functional.pad(t, (0, T - t.shape[-1]), value=t.min().item())
                        return t[..., :T]
                    mel_input = torch.cat([_pc(fine), _pc(mid), _pc(coarse)], dim=0).unsqueeze(0).to(device)
                else:
                    def _pad(arr, T):
                        t = torch.from_numpy(arr).unsqueeze(0)
                        if t.shape[-1] < T: t = torch.nn.functional.pad(t, (0, T - t.shape[-1]))
                        return t[..., :T]
                    max_T = max(fine.shape[-1], mid.shape[-1], coarse.shape[-1])
                    mel_input = (
                        _pad(fine, max_T).unsqueeze(0).to(device),
                        _pad(mid,  max_T).unsqueeze(0).to(device),
                        _pad(coarse, max_T).unsqueeze(0).to(device),
                    )
            else:
                mid = np.load(_resolve_path(row["spec_mid_norm_path"], root)).astype(np.float32)
                t   = torch.from_numpy(mid).unsqueeze(0)
                if t.shape[-1] < 224:
                    t = torch.nn.functional.pad(t, (0, 224 - t.shape[-1]), value=t.min().item())
                mel_input = t[..., :224].unsqueeze(0).to(device)

            pitch_input = torch.tensor([[float(row["pitch_norm"])]], dtype=torch.float32).to(device)

            # Predict
            pred_norm = model(mel_input, pitch_input).squeeze(0).cpu().tolist()
            pred_params = denormalize_params(pred_norm, param_order)

            # Render with Vital
            rendered = render_with_vital(pred_params, midi_note)
            if rendered is None:
                continue

            # Compute MSS
            mss = mss_loss(orig_audio, rendered)
            all_results.append(mss)

            if (i + 1) % 20 == 0:
                print(f"    {i+1}/{len(subset)} done...")

        except Exception as e:
            print(f"  [MSS row {i} error] {e}")
            continue

    if not all_results:
        return None

    # Aggregate
    agg: Dict[str, float] = {}
    for key in all_results[0]:
        agg[key] = float(np.mean([r[key] for r in all_results]))
    agg["n_samples"] = len(all_results)
    return agg


def _resolve_path(stored: str, root: Path) -> Path:
    p = Path(stored)
    if p.exists():
        return p
    parts = p.parts
    anchor = "data_pipeline"
    if anchor in parts:
        idx = parts.index(anchor)
        p = root.parent / Path(*parts[idx:])
    if p.exists():
        return p
    raise FileNotFoundError(f"Cannot resolve: {stored}")


# ── Main test loop ────────────────────────────────────────────────────────────

def test_all_splits(args: argparse.Namespace) -> None:
    device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    multiscale: bool = not args.no_multiscale

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    model_dir = CHECKPOINTS_DIR / args.model_name
    log_path  = model_dir / "test_results.txt"

    def log(msg: str) -> None:
        print(msg)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    if not model_dir.exists():
        print(f"Error: model dir not found: {model_dir}")
        return

    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"Test Results for Model: {args.model_name}\n{'='*42}\n")

    log(f"Device: {device}")
    log(f"Checkpoints: {model_dir}")

    param_order = get_param_order()
    collate_fn  = get_collate_fn(args.model_name, multiscale)

    split_results: List[Dict[str, float]] = []
    best_split_idx     = -1
    best_split_mae     = float("inf")
    best_split_metrics: Dict[str, float] = {}
    best_split_rows:    List[Dict[str, Any]] = []

    # ── Tier 1: MAE across all splits ────────────────────────────────────────
    for split_idx in range(5):
        log(f"\nTesting Split {split_idx}...")

        split_dir  = SPLITS_DIR / f"split_{split_idx}"
        test_jsonl = split_dir / "test_norm.jsonl"
        ckpt_path  = model_dir / f"best_{args.model_name}_split_{split_idx}.pt"

        if not test_jsonl.exists():
            log(f" -> test_norm.jsonl not found, skipping.")
            continue
        if not ckpt_path.exists():
            log(f" -> checkpoint not found, skipping.")
            continue

        try:
            test_ds = MultiScaleMelDataset(test_jsonl, param_order, multiscale=multiscale)
            test_loader = DataLoader(
                test_ds, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=True,
                collate_fn=collate_fn, persistent_workers=(args.num_workers > 0),
            )
        except Exception as e:
            log(f" -> Dataset error: {e}")
            continue

        ckpt  = torch.load(ckpt_path, map_location=device)
        model = build_model(args.model_name, multiscale=multiscale)
        model.load_state_dict(ckpt["model_state"])
        model.to(device)

        metrics = evaluate(model, test_loader, device, param_order, args.model_name, multiscale)
        mae = metrics["mae"]
        log(f" -> MAE: {mae:.4f}")
        split_results.append(metrics)

        if mae < best_split_mae:
            best_split_mae     = mae
            best_split_idx     = split_idx
            best_split_metrics = metrics
            # Keep model + rows for MSS evaluation
            best_model     = model
            best_split_rows = test_ds.rows

    if not split_results:
        log("\nNo splits evaluated.")
        return

    # ── Aggregate ─────────────────────────────────────────────────────────────
    maes     = [r["mae"] for r in split_results]
    mean_mae = float(np.mean(maes))
    std_mae  = float(np.std(maes))

    log(f"\n{'='*42}")
    log(f"   RESULTS: {args.model_name}")
    log(f"{'='*42}")
    log(f"Average Test MAE: {mean_mae:.4f} ± {std_mae:.4f}")
    log(f"Best Split: {best_split_idx} ({best_split_mae:.4f})")

    log(f"\nDetailed Breakdown (Best Split):")
    for k in [k for k in best_split_metrics if k.startswith("mae/")]:
        name = k[len("mae/"):]
        log(f" {name:<35}: {best_split_metrics[k]:.4f}")

    # ── Tier 2: MSS on random subset ──────────────────────────────────────────
    if args.mss_subset > 0 and best_split_idx >= 0:
        log(f"\n{'='*42}")
        log(f"   MSS EVALUATION (N={args.mss_subset} subset, Split {best_split_idx})")
        log(f"{'='*42}")

        mss_results = evaluate_mss_subset(
            model      = best_model,
            test_rows  = best_split_rows,
            param_order= param_order,
            device     = device,
            model_name = args.model_name,
            multiscale = multiscale,
            n_subset   = args.mss_subset,
            seed       = 42,
        )

        if mss_results:
            for n_fft in (2048, 1024, 512, 256, 128):
                log(f"MSS @ FFT-{n_fft:<5}: {mss_results.get(f'mss_fft{n_fft}', float('nan')):.4f}")
            log(f"MSS Average    : {mss_results.get('mss_avg', float('nan')):.4f}")
            log(f"Samples used   : {int(mss_results.get('n_samples', 0))}")
        else:
            log("MSS evaluation failed (Vital unavailable or no valid samples).")

    log(f"\nResults saved to: {log_path}")


# ── CLI ────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate synthInvV2 models")
    p.add_argument("--model_name",    type=str, default="convnext-tiny-v2",
                   help=f"One of: {list(PRESETS)}")
    p.add_argument("--batch_size",    type=int, default=256)
    p.add_argument("--num_workers",   type=int, default=4)
    p.add_argument("--mss_subset",    type=int, default=100,
                   help="Number of samples to evaluate with Vital MSS (0 = skip)")
    p.add_argument("--no_multiscale", action="store_true",
                   help="Use mid-scale only (for *-mid ablation presets)")
    return p.parse_args()


if __name__ == "__main__":
    test_all_splits(parse_args())
