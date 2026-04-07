"""
synthInvV2 inference script.

Usage:
    # Predict parameters only (print to console)
    python models/inference.py <audio.wav> [--model_name convnext-tiny-v2] [--split 0]

    # Predict + render output audio via Vital VST
    python models/inference.py <audio.wav> --render [--output out.wav] [--midi_note 60]

Parameter pipeline:
    raw model output [0,1]
        → denormalize  (linear or log10, per NORMALIZATION_CONFIG)
        → snap to grid (discrete params snapped to nearest valid value)
        → setattr on Vital plugin
        → render WAV
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

# ── Path setup ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "data_pipeline"))

from models.models import build_model, get_param_order, PRESETS
from config.file_paths import SPLITS_DIR, CHECKPOINTS_DIR
from config.parameters_config import NORMALIZATION_CONFIG, MULTISCALE_CONFIG, MEL_CONFIG
from config.vital_config import MIDI_INFO, VITAL_VST3_PLUGIN_PATH, VITAL_PRESET_FILE_PATH


# ── Denormalization ────────────────────────────────────────────────────────────
_EPS = 1e-4

def denormalize_param(name: str, value_norm: float) -> float:
    """Convert model output [0,1] → physical Vital parameter value."""
    cfg  = NORMALIZATION_CONFIG["parameters"][name]
    xmin = float(cfg["min"])
    xmax = float(cfg["max"])
    if cfg.get("scale") == "log10":
        zmin = math.log10(max(xmin, _EPS))
        zmax = math.log10(max(xmax, _EPS))
        return float(10 ** (value_norm * (zmax - zmin) + zmin))
    return float(value_norm * (xmax - xmin) + xmin)


# ── Discrete snapping ─────────────────────────────────────────────────────────
#
# Some Vital parameters only accept values on a fixed grid (e.g. unison_voices
# is an integer 1-8, transpose is an integer -24..24).  Even parameters marked
# with resolution=1001 need snapping so we send an exact grid value rather than
# an arbitrary float — Vital may silently round, but being explicit is safer.
#
# Grid construction mirrors how the dataset was generated:
#   linear params → np.linspace(min, max, resolution)
#   log10  params → linspace in log-space, then 10**z
#
# Parameters WITHOUT a "resolution" key are continuous — no snapping applied.

def _build_grid(name: str) -> Optional[np.ndarray]:
    cfg = NORMALIZATION_CONFIG["parameters"][name]
    resolution = cfg.get("resolution")
    if resolution is None:
        return None  # continuous parameter
    xmin = float(cfg["min"])
    xmax = float(cfg["max"])
    if cfg.get("scale") == "log10":
        zmin = math.log10(max(xmin, _EPS))
        zmax = math.log10(max(xmax, _EPS))
        return 10 ** np.linspace(zmin, zmax, resolution)
    else:
        return np.linspace(xmin, xmax, int(resolution))


# Build grids once at import time
_GRIDS: Dict[str, Optional[np.ndarray]] = {
    name: _build_grid(name)
    for name in NORMALIZATION_CONFIG["parameters"]
}


def snap_to_grid(name: str, value: float) -> float:
    """
    Snap a denormalized parameter value to the nearest valid grid point.

    Discrete parameters (resolution key present):
        oscillator_1_unison_voices  → nearest int in [1..8]
        oscillator_2_transpose      → nearest int in [-24..24]
        envelope_*_attack/decay     → nearest point in 1001-step log10 grid
        filter_1_cutoff             → nearest point in 1001-step linear grid

    Continuous parameters (no resolution key):
        oscillator_*_wave_frame, *_level, *_detune, filter_1_resonance,
        modulation_1_amount, reverb_mix  → returned unchanged
    """
    grid = _GRIDS.get(name)
    if grid is None:
        return value
    idx = int(np.argmin(np.abs(grid - value)))
    return float(grid[idx])


def prepare_params(predicted_norm: list, param_order: list) -> Dict[str, float]:
    """
    Full pipeline: [0,1] model output → denormalize → snap → ready for Vital.
    Returns dict {param_name: physical_value}.
    """
    result = {}
    for name, v_norm in zip(param_order, predicted_norm):
        v_phys  = denormalize_param(name, v_norm)
        v_snapped = snap_to_grid(name, v_phys)
        result[name] = v_snapped
    return result


# ── Vital parameter setting (handles float + string-enum types) ────────────────
import re as _re

def _parse_numeric(s: str) -> float:
    """Extract the leading numeric part from strings like '3v', '0.003 secs', '-11 semitones'."""
    m = _re.match(r'^([+-]?\d+\.?\d*(?:[eE][+-]?\d+)?)', s.strip())
    return float(m.group(1)) if m else float("inf")


def _find_closest_valid(valid_values: list, target: float) -> str:
    """Return the string from valid_values whose numeric part is closest to target."""
    return min(valid_values, key=lambda s: abs(_parse_numeric(s) - target))


def _set_param(plugin, name: str, value: float) -> str:
    """
    Set a Vital parameter robustly.

    Vital exposes two types of parameters via pedalboard:
      - Float params  → accept raw Python float (wave_frame, level, detune, etc.)
      - Indexed params → accept a specific string from a fixed list, e.g.:
            oscillator_1_unison_voices: ['1v', '2v', ..., '16v']
            envelope_1_attack:          ['0 secs', '3.2e-11 secs', ...]
            filter_1_cutoff:            ['-52 semitones', ..., '76 semitones']

    Strategy: try float first; on 'not in list of valid values' error, parse the
    valid list from the error message, pick the closest by numeric value, retry.

    Returns: 'ok', 'snapped:<chosen_str>', or 'skipped:<reason>'
    """
    try:
        setattr(plugin, name, value)
        return "ok"
    except AttributeError:
        return "skipped:not found in plugin"
    except Exception as e:
        err = str(e)
        if "not in list of valid values" in err:
            # Parse valid strings from the error message
            valid = _re.findall(r"'([^']+)'", err)
            # First entry is the rejected value itself — filter it out
            valid = [v for v in valid if v != str(value)]
            if not valid:
                return f"skipped:no valid values parsed"
            chosen = _find_closest_valid(valid, value)
            try:
                setattr(plugin, name, chosen)
                return f"snapped:{chosen}"
            except Exception as e2:
                return f"skipped:retry failed ({e2})"
        return f"skipped:unexpected error ({e})"


# ── Vital rendering ───────────────────────────────────────────────────────────

def render_with_vital(
    params: Dict[str, float],
    midi_note: int,
    output_path: Path,
) -> bool:
    """
    Load Vital VST3, load the base preset, apply predicted parameters,
    render a MIDI note and save stereo WAV.

    Parameter setting order:
      1. load_preset()  — resets all params to base preset values
      2. set each predicted param (float or string-enum, auto-detected)
      3. render MIDI note_on/note_off → save stereo WAV

    Returns True on success, False on failure.
    """
    try:
        from pedalboard import load_plugin
        from mido import Message
        import soundfile as sf
    except ImportError as e:
        print(f"[render] Missing dependency: {e}")
        print("  Install with: pip install pedalboard mido soundfile")
        return False

    sr       = MIDI_INFO["SAMPLE_RATE"]
    duration = MIDI_INFO["DURATION_SECONDS"]
    velocity = MIDI_INFO["VELOCITY"]
    buf_size = MIDI_INFO["BUFFER_SIZE"]

    plugin_path = str(VITAL_VST3_PLUGIN_PATH)
    preset_path = str(VITAL_PRESET_FILE_PATH)

    print(f"\n[render] Loading Vital from: {plugin_path}")
    try:
        plugin = load_plugin(plugin_path)
    except Exception as e:
        print(f"[render] ERROR: Could not load Vital plugin: {e}")
        return False

    print(f"[render] Loading preset: {preset_path}")
    try:
        plugin.load_preset(preset_path)
    except Exception as e:
        print(f"[render] ERROR: Could not load preset: {e}")
        del plugin
        return False

    # ── Set parameters ─────────────────────────────────────────────────────
    print("[render] Applying predicted parameters:")
    for name, value in params.items():
        cfg      = NORMALIZATION_CONFIG["parameters"][name]
        unit     = cfg.get("unit", "")
        unit_str = f"  ({unit})" if unit else ""
        result   = _set_param(plugin, name, value)

        if result == "ok":
            print(f"  {name:<35}: {value:.4f}{unit_str}")
        elif result.startswith("snapped:"):
            chosen = result[len("snapped:"):]
            print(f"  {name:<35}: {value:.4f}{unit_str}  -> snapped to '{chosen}'")
        else:
            print(f"  {name:<35}: {value:.4f}{unit_str}  [{result}]")

    # ── Render ─────────────────────────────────────────────────────────────
    print(f"\n[render] Rendering MIDI note {midi_note} "
          f"({duration}s @ {sr}Hz, velocity={velocity}) ...")
    try:
        msgs = [
            Message("note_on",  note=midi_note, velocity=velocity, time=0),
            Message("note_off", note=midi_note, velocity=0,        time=duration),
        ]
        audio = plugin(
            midi_messages=msgs,
            duration=float(duration),
            sample_rate=sr,
            num_channels=2,
            buffer_size=buf_size,
        )
    except Exception as e:
        print(f"[render] ERROR during render: {e}")
        del plugin
        return False
    finally:
        del plugin

    # audio shape: (2, N) — stereo, float32
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        sf.write(str(output_path), audio.T, sr)
        print(f"[render] Saved: {output_path}")
    except Exception as e:
        print(f"[render] ERROR saving WAV: {e}")
        return False

    return True


# ── Feature extraction ─────────────────────────────────────────────────────────

def extract_multiscale_mels(wav_path: Path, sr: int = 44100) -> Dict[str, np.ndarray]:
    """Extract fine/mid/coarse mel spectrograms from an audio file."""
    import librosa

    y, _ = librosa.load(str(wav_path), sr=sr, mono=True)
    mels: Dict[str, np.ndarray] = {}
    for scale, cfg in MULTISCALE_CONFIG.items():
        S = librosa.feature.melspectrogram(
            y=y, sr=sr,
            n_mels=MEL_CONFIG["n_mels"],
            n_fft=cfg["n_fft"],
            hop_length=cfg["hop_length"],
            fmin=MEL_CONFIG["fmin"],
            fmax=MEL_CONFIG["fmax"],
            power=MEL_CONFIG["power"],
        )
        mels[scale] = librosa.power_to_db(S, ref=1.0).astype(np.float32)
    return mels


def normalize_mel(spec: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((spec - mean[:, None]) / (std[:, None] + 1e-6)).astype(np.float32)


def load_split_stats(split_dir: Path):
    stats = {}
    for scale in ("fine", "mid", "coarse"):
        p = split_dir / f"mel_stats_{scale}.npz"
        if not p.exists():
            raise FileNotFoundError(f"Missing mel stats: {p}. Run the data pipeline first.")
        data = np.load(p)
        stats[scale] = (data["mel_mean"], data["mel_std"])
    return stats


# ── Inference ─────────────────────────────────────────────────────────────────

def run_inference(
    wav_path: Path,
    model_name: str = "convnext-tiny-v2",
    split_idx: int = 0,
    midi_note: Optional[int] = None,
    multiscale: bool = True,
) -> Dict[str, float]:
    """
    Run the model and return snapped, denormalized parameters ready for Vital.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    split_dir = SPLITS_DIR / f"split_{split_idx}"
    ckpt_path = CHECKPOINTS_DIR / model_name / f"best_{model_name}_split_{split_idx}.pt"

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            f"Train the model first: python models/train.py --model_name {model_name}"
        )

    stats  = load_split_stats(split_dir)
    sr     = MIDI_INFO["SAMPLE_RATE"]
    mels   = extract_multiscale_mels(wav_path, sr=sr)

    norm_mels = {
        scale: normalize_mel(mels[scale], *stats[scale])
        for scale in ("fine", "mid", "coarse")
    }

    is_pretrained = "convnext" in model_name or "ast" in model_name

    if multiscale:
        if is_pretrained:
            target_T = 224
            def _pc(arr):
                t = torch.from_numpy(arr).unsqueeze(0)
                if t.shape[-1] < target_T:
                    t = torch.nn.functional.pad(t, (0, target_T - t.shape[-1]), value=t.min().item())
                return t[..., :target_T]
            mel_input = torch.cat(
                [_pc(norm_mels["fine"]), _pc(norm_mels["mid"]), _pc(norm_mels["coarse"])], dim=0
            ).unsqueeze(0).to(device)
        else:
            max_T = max(m.shape[-1] for m in norm_mels.values())
            def _pad(arr):
                t = torch.from_numpy(arr).unsqueeze(0)
                if t.shape[-1] < max_T:
                    t = torch.nn.functional.pad(t, (0, max_T - t.shape[-1]))
                return t.unsqueeze(0).to(device)
            mel_input = (
                _pad(norm_mels["fine"]),
                _pad(norm_mels["mid"]),
                _pad(norm_mels["coarse"]),
            )
    else:
        t = torch.from_numpy(norm_mels["mid"]).unsqueeze(0)
        if t.shape[-1] < 224:
            t = torch.nn.functional.pad(t, (0, 224 - t.shape[-1]), value=t.min().item())
        mel_input = t[..., :224].unsqueeze(0).to(device)

    if midi_note is None:
        midi_note = 60
        print("[inference] No MIDI note provided, defaulting to 60 (middle C).")

    pitch_min, pitch_max = 12.0, 84.0
    pitch_norm  = (midi_note - pitch_min) / (pitch_max - pitch_min)
    pitch_input = torch.tensor([[pitch_norm]], dtype=torch.float32).to(device)

    ckpt  = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(model_name, multiscale=multiscale)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    with torch.no_grad():
        pred_norm = model(mel_input, pitch_input).squeeze(0).cpu().tolist()

    param_order = get_param_order()
    return prepare_params(pred_norm, param_order)


# ── CLI ────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predict Vital synth parameters from audio")
    p.add_argument("audio",          type=str, help="Path to input .wav file")
    p.add_argument("--model_name",   type=str, default="convnext-tiny-v2",
                   help=f"Model preset. One of: {list(PRESETS)}")
    p.add_argument("--split",        type=int, default=0,
                   help="Which split's checkpoint to load (0–4)")
    p.add_argument("--midi_note",    type=int, default=None,
                   help="MIDI note used when the sound was recorded (0–127)")
    p.add_argument("--no_multiscale", action="store_true",
                   help="Use mid-scale only (for *-mid ablation presets)")
    p.add_argument("--render",       action="store_true",
                   help="Render predicted parameters through Vital VST and save WAV")
    p.add_argument("--output",       type=str, default=None,
                   help="Output WAV path for --render (default: <input>_predicted.wav)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    wav  = Path(args.audio)
    if not wav.exists():
        print(f"Error: audio file not found: {wav}")
        sys.exit(1)

    params = run_inference(
        wav_path   = wav,
        model_name = args.model_name,
        split_idx  = args.split,
        midi_note  = args.midi_note,
        multiscale = not args.no_multiscale,
    )

    # ── Print predicted parameters ─────────────────────────────────────────
    print(f"\nPredicted Vital parameters for: {wav.name}")
    print(f"{'='*52}")
    for name, value in params.items():
        cfg      = NORMALIZATION_CONFIG["parameters"][name]
        unit     = cfg.get("unit", "")
        discrete = "resolution" in cfg
        tag      = " [discrete]" if discrete else ""
        unit_str = f"  ({unit})" if unit else ""
        print(f"  {name:<35}: {value:.4f}{unit_str}{tag}")

    # ── Optionally render via Vital ────────────────────────────────────────
    if args.render:
        if args.output:
            out_path = Path(args.output)
        else:
            out_path = wav.parent / (wav.stem + "_predicted.wav")

        midi = args.midi_note if args.midi_note is not None else 60
        ok   = render_with_vital(params, midi, out_path)
        if not ok:
            print("[render] Rendering failed.")
            sys.exit(1)
