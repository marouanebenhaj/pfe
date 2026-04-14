"""
Universal evaluation script — works with V2 and V3 models.

Tier 1  — MAE on the full test set (per-parameter + mean)
Tier 2  — MSS: renders ground-truth params AND predicted params via Vital,
           computes multi-scale spectral loss between the two renders.
           (Original WAV files are not required.)

Usage:
    # V3 model (single split, auto-detected)
    python -m models.test --model_name convnext-tiny-v2

    # V2 model (5-fold, auto-detected)
    python -m models.test --model_name convnext-tiny-v2 --version v2

    # Skip MSS
    python -m models.test --model_name convnext-tiny-v2 --mss_subset 0
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import bisect
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# ── Path setup ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent   # synthInvV3/
REPO_ROOT    = PROJECT_ROOT.parent                       # SynthInv/

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "data_pipeline"))

from models.models import build_model, get_param_order, PRESETS
from models.train  import MultiScaleMelDataset, evaluate, get_collate_fn
from config.file_paths           import SPLITS_DIR, CHECKPOINTS_DIR
from config.vital_config         import VITAL_VST3_PLUGIN_PATH, VITAL_PRESET_FILE_PATH, MIDI_INFO
from config.parameters_config    import NORMALIZATION_CONFIG


# ── Version-specific path resolution ─────────────────────────────────────────

def _splits_dir(version: str) -> Path:
    if version == "v2":
        return REPO_ROOT / "synthInvV2" / "data_pipeline" / "data" / "splits"
    return SPLITS_DIR   # V3 default


def _checkpoints_dir(version: str) -> Path:
    if version == "v2":
        return REPO_ROOT / "synthInvV2" / "checkpoints"
    return CHECKPOINTS_DIR


def _checkpoint_path(model_dir: Path, model_name: str, split_idx: int, version: str) -> Path:
    if version == "v2":
        return model_dir / f"best_{model_name}_split_{split_idx}.pt"
    return model_dir / f"best_{model_name}.pt"


def _num_splits(version: str) -> int:
    return 5 if version == "v2" else 1


# ── Parameter denormalization ─────────────────────────────────────────────────

_EPS_TIME = 1e-4

_DISCRETE_VALUES_DIR = REPO_ROOT / "synthInvV1" / "data_pipeline" / "data" / "parameters" / "discrete_values"


def _parse_discrete_value(s: str) -> float:
    return float(s.replace(" secs", "").replace(" semitones", "").replace("v", "").strip())


def _load_discrete_values() -> Dict[str, List[float]]:
    result: Dict[str, List[float]] = {}
    if not _DISCRETE_VALUES_DIR.exists():
        return result
    for json_file in _DISCRETE_VALUES_DIR.glob("*_values.json"):
        param_name = json_file.stem.replace("_values", "")
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
            raw  = data["values"] if isinstance(data, dict) else data
            result[param_name] = sorted(_parse_discrete_value(v) for v in raw)
        except Exception:
            pass
    return result


DISCRETE_VALUES: Dict[str, List[float]] = _load_discrete_values()


def _snap_to_nearest(value: float, sorted_vals: List[float]) -> float:
    idx = bisect.bisect_left(sorted_vals, value)
    if idx == 0:
        return sorted_vals[0]
    if idx == len(sorted_vals):
        return sorted_vals[-1]
    lo, hi = sorted_vals[idx - 1], sorted_vals[idx]
    return lo if abs(value - lo) <= abs(value - hi) else hi


def denormalize_param(name: str, value_norm: float) -> float:
    cfg  = NORMALIZATION_CONFIG["parameters"][name]
    xmin = float(cfg["min"])
    xmax = float(cfg["max"])
    if cfg.get("scale") == "log10":
        zmin = math.log10(max(xmin, _EPS_TIME))
        zmax = math.log10(max(xmax, _EPS_TIME))
        z    = value_norm * (zmax - zmin) + zmin
        continuous = float(10 ** z)
    else:
        continuous = float(value_norm * (xmax - xmin) + xmin)
    if name in DISCRETE_VALUES:
        return _snap_to_nearest(continuous, DISCRETE_VALUES[name])
    return continuous


def denormalize_params(predicted_norm: List[float], param_order: List[str]) -> Dict[str, float]:
    return {name: denormalize_param(name, v) for name, v in zip(param_order, predicted_norm)}


def format_for_vital(name: str, value: float):
    if name in ("envelope_1_attack", "envelope_1_decay",
                "envelope_2_attack", "envelope_2_decay"):
        return f"{value} secs"
    if name == "filter_1_cutoff":
        return f"{value} semitones"
    if name == "oscillator_1_unison_voices":
        return f"{int(round(value))}v"
    if name == "oscillator_2_transpose":
        return str(value)
    return value


# ── Vital rendering ───────────────────────────────────────────────────────────

def render_with_vital(param_dict: Dict[str, float], midi_note: int) -> Optional[np.ndarray]:
    """Render mono float32 audio from a param dict via Vital. Returns None on failure."""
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
                setattr(plugin, param_name, format_for_vital(param_name, param_value))
            except Exception:
                pass

        msgs = [
            Message("note_on",  note=midi_note, velocity=velocity, time=0),
            Message("note_off", note=midi_note, velocity=0,        time=duration),
        ]
        audio = plugin(
            midi_messages=msgs, duration=duration,
            sample_rate=sr, num_channels=2, buffer_size=buf_size,
        )
        del plugin
        return audio.mean(axis=0).astype(np.float32)
    except Exception as e:
        print(f"  [Vital render error] {e}")
        return None


# ── MSS ───────────────────────────────────────────────────────────────────────

def mss_loss(
    audio_a: np.ndarray,
    audio_b: np.ndarray,
    fft_sizes: Tuple[int, ...] = (8192, 2048, 512, 128),
) -> Dict[str, float]:
    import librosa
    min_len = min(len(audio_a), len(audio_b))
    a, b    = audio_a[:min_len], audio_b[:min_len]
    total   = 0.0
    results: Dict[str, float] = {}
    for n_fft in fft_sizes:
        hop = n_fft // 4
        S_a = np.abs(librosa.stft(a, n_fft=n_fft, hop_length=hop))
        S_b = np.abs(librosa.stft(b, n_fft=n_fft, hop_length=hop))
        sc  = np.linalg.norm(S_a - S_b, "fro") / (np.linalg.norm(S_a, "fro") + 1e-8)
        lm  = float(np.mean(np.abs(np.log(S_a + 1e-7) - np.log(S_b + 1e-7))))
        val = float(sc) + lm
        results[f"mss_fft{n_fft}"] = val
        total += val
    results["mss_avg"] = total / len(fft_sizes)
    return results


# ── Path resolution ───────────────────────────────────────────────────────────

def _resolve_path(stored: str, root: Path) -> Path:
    p = Path(stored)
    if p.exists():
        return p
    parts  = p.parts
    anchor = "data_pipeline"
    if anchor in parts:
        idx = parts.index(anchor)
        p   = root.parent / Path(*parts[idx:])
    if p.exists():
        return p
    raise FileNotFoundError(f"Cannot resolve: {stored}")


# ── MSS subset evaluation ─────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_mss_subset(
    model:      nn.Module,
    test_rows:  List[Dict[str, Any]],
    param_order: List[str],
    device:     torch.device,
    model_name: str,
    multiscale: bool,
    n_subset:   int,
    seed:       int = 42,
) -> Optional[Dict[str, float]]:
    """
    For each sampled row:
      1. Render ground-truth params via Vital  (reference)
      2. Predict params from mel, render via Vital  (prediction)
      3. Compute MSS between the two renders
    No original WAV files required.
    """
    rng    = random.Random(seed)
    subset = rng.sample(test_rows, min(n_subset, len(test_rows)))
    root   = PROJECT_ROOT / "data_pipeline"
    all_results: List[Dict[str, float]] = []

    model.eval()
    print(f"\n  MSS evaluation on {len(subset)} samples (Vital render)...")

    for i, row in enumerate(subset):
        try:
            midi_note = int(row.get("midi_note", 60))

            # ── Ground-truth render ──────────────────────────────────────────
            gt_norm   = row["normalized_params"]
            gt_params = denormalize_params(
                [float(gt_norm[k]) for k in param_order], param_order
            )
            ref_audio = render_with_vital(gt_params, midi_note)
            if ref_audio is None:
                continue

            # ── Model prediction ─────────────────────────────────────────────
            if multiscale:
                fine   = np.load(_resolve_path(row["spec_fine_norm_path"],   root)).astype(np.float32)
                mid    = np.load(_resolve_path(row["spec_mid_norm_path"],    root)).astype(np.float32)
                coarse = np.load(_resolve_path(row["spec_coarse_norm_path"], root)).astype(np.float32)

                is_pretrained = "convnext" in model_name or "ast" in model_name
                if is_pretrained:
                    T = 224
                    def _pc(arr):
                        t = torch.from_numpy(arr).unsqueeze(0)
                        t = F.pad(t, (0, max(0, T - t.shape[-1])), value=t.min().item())
                        return t[..., :T]
                    mel_input = torch.cat([_pc(fine), _pc(mid), _pc(coarse)], dim=0).unsqueeze(0).to(device)
                else:
                    max_T = max(fine.shape[-1], mid.shape[-1], coarse.shape[-1])
                    def _pad(arr):
                        t = torch.from_numpy(arr).unsqueeze(0)
                        return F.pad(t, (0, max(0, max_T - t.shape[-1])))
                    mel_input = (
                        _pad(fine).unsqueeze(0).to(device),
                        _pad(mid).unsqueeze(0).to(device),
                        _pad(coarse).unsqueeze(0).to(device),
                    )
            else:
                mid = np.load(_resolve_path(row["spec_mid_norm_path"], root)).astype(np.float32)
                t   = torch.from_numpy(mid).unsqueeze(0)
                t   = F.pad(t, (0, max(0, 224 - t.shape[-1])), value=t.min().item())
                mel_input = t[..., :224].unsqueeze(0).to(device)

            pitch_input = torch.tensor([[float(row["pitch_norm"])]], dtype=torch.float32).to(device)
            pred_norm   = model(mel_input, pitch_input).squeeze(0).cpu().tolist()
            pred_params = denormalize_params(pred_norm, param_order)

            # ── Predicted render ─────────────────────────────────────────────
            pred_audio = render_with_vital(pred_params, midi_note)
            if pred_audio is None:
                continue

            mss = mss_loss(ref_audio, pred_audio)
            all_results.append(mss)

            if (i + 1) % 10 == 0:
                print(f"    {i+1}/{len(subset)} done  avg_mss={np.mean([r['mss_avg'] for r in all_results]):.4f}")

        except Exception as e:
            print(f"  [MSS row {i} error] {e}")

    if not all_results:
        return None

    agg: Dict[str, float] = {
        k: float(np.mean([r[k] for r in all_results]))
        for k in all_results[0]
    }
    agg["n_samples"] = len(all_results)
    return agg


# ── Main evaluation loop ──────────────────────────────────────────────────────

def run_evaluation(args: argparse.Namespace) -> None:
    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    multiscale = not args.no_multiscale
    version    = args.version

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    splits_dir  = _splits_dir(version)
    model_dir   = _checkpoints_dir(version) / args.model_name
    log_path    = model_dir / "test_results.txt"
    num_splits  = _num_splits(version)

    def log(msg: str) -> None:
        print(msg)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    if not model_dir.exists():
        print(f"Error: checkpoint dir not found: {model_dir}")
        return

    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"Test Results — {args.model_name}  (version={version})\n{'='*50}\n")

    log(f"Device:      {device}")
    log(f"Version:     {version}  ({num_splits} split(s))")
    log(f"Checkpoints: {model_dir}")

    param_order  = get_param_order()
    collate_fn   = get_collate_fn(args.model_name, multiscale)
    split_results:     List[Dict[str, float]] = []
    split_mss_results: List[Dict[str, float]] = []
    best_split_mae     = float("inf")
    best_split_metrics: Dict[str, float]      = {}
    best_split_idx     = -1

    for split_idx in range(num_splits):
        log(f"\n--- Split {split_idx} ---")

        split_dir  = splits_dir / f"split_{split_idx}"
        test_jsonl = split_dir / "test_norm.jsonl"
        ckpt_path  = _checkpoint_path(model_dir, args.model_name, split_idx, version)

        if not test_jsonl.exists():
            log(f"  test_norm.jsonl not found — skipping.")
            continue
        if not ckpt_path.exists():
            log(f"  checkpoint not found: {ckpt_path.name} — skipping.")
            continue

        try:
            test_ds = MultiScaleMelDataset(test_jsonl, param_order, multiscale=multiscale)
            test_loader = DataLoader(
                test_ds, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=True,
                collate_fn=collate_fn, persistent_workers=(args.num_workers > 0),
            )
        except Exception as e:
            log(f"  Dataset error: {e}")
            continue

        ckpt  = torch.load(ckpt_path, map_location=device, weights_only=True)
        model = build_model(args.model_name, multiscale=multiscale)
        model.load_state_dict(ckpt["model_state"])
        model.to(device)

        metrics = evaluate(model, test_loader, device, param_order, args.model_name, multiscale)
        mae     = metrics["mae"]
        log(f"  MAE: {mae:.4f}  (eval_mae at checkpoint: {ckpt.get('eval_mae', float('nan')):.4f})")
        split_results.append(metrics)

        if mae < best_split_mae:
            best_split_mae     = mae
            best_split_idx     = split_idx
            best_split_metrics = metrics

        if args.mss_subset > 0:
            log(f"  Running MSS (N={args.mss_subset})...")
            mss = evaluate_mss_subset(
                model=model, test_rows=test_ds.rows, param_order=param_order,
                device=device, model_name=args.model_name, multiscale=multiscale,
                n_subset=args.mss_subset, seed=42 + split_idx,
            )
            if mss:
                log(f"  MSS avg: {mss['mss_avg']:.4f}  (N={int(mss['n_samples'])})")
                split_mss_results.append(mss)
            else:
                log("  MSS failed (Vital unavailable or no valid samples).")

    if not split_results:
        log("\nNo splits evaluated.")
        return

    # ── Summary ───────────────────────────────────────────────────────────────
    maes     = [r["mae"] for r in split_results]
    mean_mae = float(np.mean(maes))
    std_mae  = float(np.std(maes))

    log(f"\n{'='*50}")
    log(f"  RESULTS: {args.model_name}  [{version}]")
    log(f"{'='*50}")
    log(f"  Mean Test MAE : {mean_mae:.4f} ± {std_mae:.4f}")
    log(f"  Best Split    : {best_split_idx}  (MAE={best_split_mae:.4f})")

    log(f"\n  Per-parameter MAE (best split):")
    for k in sorted([k for k in best_split_metrics if k.startswith("mae/")]):
        name = k[len("mae/"):]
        log(f"    {name:<35}: {best_split_metrics[k]:.4f}")

    if split_mss_results:
        log(f"\n{'='*50}")
        log(f"  MSS EVALUATION  (N={args.mss_subset}/split, {len(split_mss_results)} splits)")
        log(f"  Reference: ground-truth params re-rendered via Vital")
        log(f"{'='*50}")
        for n_fft in (8192, 2048, 512, 128):
            key  = f"mss_fft{n_fft}"
            vals = [r[key] for r in split_mss_results if key in r]
            if vals:
                log(f"  MSS @ FFT-{n_fft:<5}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")
        avg_vals = [r["mss_avg"] for r in split_mss_results]
        log(f"  MSS Average   : {np.mean(avg_vals):.4f} ± {np.std(avg_vals):.4f}")
        log(f"  Total samples : {sum(int(r['n_samples']) for r in split_mss_results)}")
    elif args.mss_subset > 0:
        log("  MSS evaluation skipped (Vital unavailable).")

    log(f"\n  Results saved to: {log_path}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Universal evaluation — V2 and V3 models")
    p.add_argument("--model_name",    type=str, default="convnext-tiny-v2",
                   help=f"Model preset name. Available: {list(PRESETS)}")
    p.add_argument("--version",       type=str, default="v3", choices=["v2", "v3"],
                   help="Which version's checkpoints and splits to use (default: v3)")
    p.add_argument("--batch_size",    type=int, default=256)
    p.add_argument("--num_workers",   type=int, default=4)
    p.add_argument("--mss_subset",    type=int, default=100,
                   help="Samples per split for MSS evaluation (0 = skip)")
    p.add_argument("--no_multiscale", action="store_true",
                   help="Use mid-scale only (for *-mid ablation presets)")
    return p.parse_args()


if __name__ == "__main__":
    run_evaluation(parse_args())
