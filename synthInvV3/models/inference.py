"""
SynthInv V3 — inference script.

Predicts Vital synthesizer parameters from an audio file using a trained V3 model.

Usage:
    # Print predicted parameters
    python -m models.inference audio.wav --model_name convnext-tiny-v2 --midi_note 60

    # Predict + render via Vital
    python -m models.inference audio.wav --model_name convnext-tiny-v2 --midi_note 60 --render

Parameter pipeline:
    WAV
      -> torchaudio multi-scale mel (fine/mid/coarse)   [same transforms as training]
      -> Z-score normalize with split_0 mel stats
      -> model forward pass  ->  [0,1] per-parameter outputs
      -> denormalize (linear or log10, from NORMALIZATION_CONFIG)
      -> discrete snap: for discrete params, find closest value in JSON file,
                        return the original string (e.g. "2.5 secs", "3v")
      -> set on Vital plugin + render MIDI note
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Union

import librosa
import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.transforms as T

# ── Path setup ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent   # synthInvV3/
REPO_ROOT    = PROJECT_ROOT.parent                       # SynthInv/

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "data_pipeline"))

from models.models import build_model, get_param_order, PRESETS
from config.file_paths          import SPLITS_DIR, CHECKPOINTS_DIR
from config.parameters_config   import NORMALIZATION_CONFIG, MULTISCALE_CONFIG, MEL_CONFIG
from config.vital_config        import MIDI_INFO, VITAL_VST3_PLUGIN_PATH, VITAL_PRESET_FILE_PATH

# Discrete values are stored in the pfe data directory (shared across versions)
DISCRETE_VALUES_DIR = REPO_ROOT / "synthInvV1" / "data_pipeline" / "data" / "parameters" / "discrete_values"


# ── Mel extraction (matches training pipeline exactly) ────────────────────────

_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MEL_TRANSFORMS: Dict[str, T.MelSpectrogram] = {}


def _get_mel_transform(n_fft: int, hop_length: int) -> T.MelSpectrogram:
    key = f"{n_fft}_{hop_length}"
    if key not in _MEL_TRANSFORMS:
        _MEL_TRANSFORMS[key] = T.MelSpectrogram(
            sample_rate=44100,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=MEL_CONFIG["n_mels"],
            f_min=MEL_CONFIG["fmin"],
            f_max=MEL_CONFIG["fmax"],
            power=MEL_CONFIG["power"],
        ).to(_DEVICE)
    return _MEL_TRANSFORMS[key]


def extract_multiscale_mels(wav_path: Path, sr: int = 44100) -> Dict[str, np.ndarray]:
    """
    Load audio and extract fine/mid/coarse mel spectrograms using torchaudio.
    Output: dict of float32 arrays of shape (n_mels, T), in absolute dB (ref=1.0).
    Matches wav_to_mel_scale() in data_pipeline/src/src/preprocessing/mel_spec.py exactly.
    """
    y, _ = librosa.load(str(wav_path), sr=sr, mono=True)
    result: Dict[str, np.ndarray] = {}
    for scale, cfg in MULTISCALE_CONFIG.items():
        transform = _get_mel_transform(cfg["n_fft"], cfg["hop_length"])
        waveform  = torch.from_numpy(y).unsqueeze(0).to(_DEVICE)
        with torch.no_grad():
            S = transform(waveform).squeeze(0)
        result[scale] = (10.0 * torch.log10(S.clamp(min=1e-10))).cpu().numpy().astype(np.float32)
    return result


def normalize_mel(spec: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((spec - mean[:, None]) / (std[:, None] + 1e-6)).astype(np.float32)


def load_mel_stats(split_idx: int = 0) -> Dict[str, tuple]:
    """Load per-scale Z-score stats from the split directory.
    V3 stores stats directly in SPLITS_DIR (not in a split_N subdirectory).
    """
    # V3: stats are stored directly in SPLITS_DIR
    # V2 fallback: stats are stored in SPLITS_DIR/split_{split_idx}/
    stats: Dict[str, tuple] = {}
    for scale in ("fine", "mid", "coarse"):
        p = SPLITS_DIR / f"mel_stats_{scale}.npz"
        if not p.exists():
            p = SPLITS_DIR / f"split_{split_idx}" / f"mel_stats_{scale}.npz"
        if not p.exists():
            raise FileNotFoundError(f"Mel stats not found: {p}. Run data pipeline first.")
        d = np.load(p)
        stats[scale] = (d["mel_mean"], d["mel_std"])
    return stats


# ── Pitch normalization ───────────────────────────────────────────────────────

def normalize_pitch(midi_note: int) -> float:
    cfg = NORMALIZATION_CONFIG["pitch"]
    return (midi_note - float(cfg["min"])) / (float(cfg["max"]) - float(cfg["min"]))


# ── Parameter denormalization ─────────────────────────────────────────────────

_EPS = 1e-4


def denormalize_param(name: str, value_norm: float) -> float:
    """Map model output [0,1] → physical Vital parameter value."""
    cfg  = NORMALIZATION_CONFIG["parameters"][name]
    xmin = float(cfg["min"])
    xmax = float(cfg["max"])
    if cfg.get("scale") == "log10":
        zmin = math.log10(max(xmin, _EPS))
        zmax = math.log10(max(xmax, _EPS))
        return float(10 ** (value_norm * (zmax - zmin) + zmin))
    return float(value_norm * (xmax - xmin) + xmin)


# ── Discrete parameter snapping ───────────────────────────────────────────────
# For discrete parameters (envelope times, filter cutoff, unison voices,
# transpose), Vital only accepts specific string values (e.g. "2.5 secs",
# "3v", "-12 semitones"). We load the full list from the JSON files produced
# during dataset generation, then snap the inferred float to the closest entry
# and return the original string to pass directly to the plugin.

def _parse_value_str(s: str) -> float:
    """Extract the leading numeric value from strings like '2.5 secs', '-11 semitones', '3v', '-24.0'."""
    m = re.match(r'^([+-]?\d+\.?\d*(?:[eE][+-]?\d+)?)', s.strip())
    return float(m.group(1)) if m else float("inf")


def _load_all_discrete_values() -> Dict[str, List[str]]:
    result: Dict[str, List[str]] = {}
    if not DISCRETE_VALUES_DIR.exists():
        return result
    for name in NORMALIZATION_CONFIG["parameters"]:
        json_path = DISCRETE_VALUES_DIR / f"{name}_values.json"
        if json_path.exists():
            data = json.loads(json_path.read_text(encoding="utf-8"))
            result[name] = data["values"]
    return result


# Loaded once at import time
_DISCRETE_VALUES: Dict[str, List[str]] = _load_all_discrete_values()


def snap_to_discrete(name: str, value: float) -> Optional[str]:
    """
    Return the closest valid string value for a discrete parameter.
    Returns None if the parameter is continuous (not in discrete values files).

    Examples:
        snap_to_discrete("envelope_1_attack", 0.5)  -> "0.5 secs"
        snap_to_discrete("oscillator_1_unison_voices", 3.2)  -> "3v"
        snap_to_discrete("filter_1_cutoff", -10.5)  -> "-11 semitones"
        snap_to_discrete("oscillator_2_transpose", -13.0)  -> "-12.0"
        snap_to_discrete("oscillator_1_level", 0.75)  -> None  (continuous)
    """
    if name not in _DISCRETE_VALUES:
        return None
    values   = _DISCRETE_VALUES[name]
    numerics = [_parse_value_str(v) for v in values]
    idx      = min(range(len(numerics)), key=lambda i: abs(numerics[i] - value))
    return values[idx]


# ── Full parameter preparation ────────────────────────────────────────────────

# Vital value type: either a float (continuous) or a string (discrete/indexed)
VitalValue = Union[float, str]


def prepare_params(
    pred_norm: List[float],
    param_order: List[str],
) -> Dict[str, VitalValue]:
    """
    Full pipeline: model [0,1] outputs → ready-to-set Vital values.

    - Continuous params  → denormalized float (e.g. oscillator_1_level = 0.75)
    - Discrete params    → closest string from JSON file (e.g. "2.5 secs", "3v")
    """
    result: Dict[str, VitalValue] = {}
    for name, v_norm in zip(param_order, pred_norm):
        v_phys = denormalize_param(name, v_norm)
        discrete_str = snap_to_discrete(name, v_phys)
        result[name] = discrete_str if discrete_str is not None else v_phys
    return result


# ── Model input preparation ───────────────────────────────────────────────────

def build_mel_input(
    norm_mels: Dict[str, np.ndarray],
    model_name: str,
    device: torch.device,
):
    """Stack normalized mels into the tensor format the model expects."""
    is_pretrained = "convnext" in model_name or "ast" in model_name

    if is_pretrained:
        # (B, 3, 128, 224) — stacked channels, fixed time width
        T_target = 224
        def _pc(arr: np.ndarray) -> torch.Tensor:
            t = torch.from_numpy(arr).unsqueeze(0)             # (1, 128, T)
            t = F.pad(t, (0, max(0, T_target - t.shape[-1])), value=t.min().item())
            return t[..., :T_target]                            # (1, 128, 224)
        return torch.cat(
            [_pc(norm_mels["fine"]), _pc(norm_mels["mid"]), _pc(norm_mels["coarse"])], dim=0
        ).unsqueeze(0).to(device)                              # (1, 3, 128, 224)

    else:
        # Baseline: tuple of (1, 1, 128, T) tensors (variable length)
        max_T = max(m.shape[-1] for m in norm_mels.values())
        def _pad(arr: np.ndarray) -> torch.Tensor:
            t = torch.from_numpy(arr).unsqueeze(0)
            return F.pad(t, (0, max(0, max_T - t.shape[-1]))).unsqueeze(0).to(device)
        return (
            _pad(norm_mels["fine"]),
            _pad(norm_mels["mid"]),
            _pad(norm_mels["coarse"]),
        )


# ── Core inference function ───────────────────────────────────────────────────

def run_inference(
    wav_path:   Path,
    model_name: str = "convnext-tiny-v2",
    split_idx:  int = 0,
    midi_note:  Optional[int] = None,
    multiscale: bool = True,
) -> Dict[str, VitalValue]:
    """
    Run the model on wav_path and return parameter dict ready for Vital.
    """
    device = _DEVICE

    # ── Load checkpoint ────────────────────────────────────────────────────
    ckpt_path = CHECKPOINTS_DIR / model_name / f"best_{model_name}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            f"Train with: python -m models.train --model_name {model_name}"
        )

    # ── Feature extraction ─────────────────────────────────────────────────
    mel_stats = load_mel_stats(split_idx)
    mels      = extract_multiscale_mels(wav_path)
    norm_mels = {scale: normalize_mel(mels[scale], *mel_stats[scale]) for scale in ("fine", "mid", "coarse")}

    # ── MIDI pitch input ───────────────────────────────────────────────────
    if midi_note is None:
        midi_note = 60
        print("[inference] No MIDI note provided — defaulting to 60 (middle C).")
    pitch_norm  = normalize_pitch(midi_note)
    pitch_input = torch.tensor([[pitch_norm]], dtype=torch.float32).to(device)

    # ── Build mel input tensor ─────────────────────────────────────────────
    mel_input = build_mel_input(norm_mels, model_name, device)

    # ── Model forward ──────────────────────────────────────────────────────
    ckpt  = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = build_model(model_name, multiscale=multiscale)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()

    with torch.no_grad():
        pred_norm = model(mel_input, pitch_input).squeeze(0).cpu().tolist()

    del model

    return prepare_params(pred_norm, get_param_order())


# ── Vital rendering ───────────────────────────────────────────────────────────

def render_with_vital(
    params:      Dict[str, VitalValue],
    midi_note:   int,
    output_path: Path,
) -> bool:
    """
    Load Vital, apply params, render midi_note, save stereo WAV.
    Discrete params are passed as strings (e.g. "2.5 secs"), continuous as floats.
    """
    try:
        from pedalboard import load_plugin
        from mido import Message
        import soundfile as sf
    except ImportError as e:
        print(f"[render] Missing dependency: {e}")
        return False

    sr       = MIDI_INFO["SAMPLE_RATE"]
    duration = MIDI_INFO["DURATION_SECONDS"]
    velocity = MIDI_INFO["VELOCITY"]
    buf_size = MIDI_INFO["BUFFER_SIZE"]

    print(f"\n[render] Loading Vital...")
    try:
        plugin = load_plugin(str(VITAL_VST3_PLUGIN_PATH))
        plugin.load_preset(str(VITAL_PRESET_FILE_PATH))
    except Exception as e:
        print(f"[render] Failed to load Vital: {e}")
        return False

    print("[render] Applying parameters:")
    for name, value in params.items():
        try:
            setattr(plugin, name, value)
            print(f"  {name:<35}: {value}")
        except Exception as e:
            print(f"  {name:<35}: {value}  [FAILED: {e}]")

    print(f"[render] Rendering MIDI {midi_note} ({duration}s)...")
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
        print(f"[render] Render failed: {e}")
        return False
    finally:
        del plugin

    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        sf.write(str(output_path), audio.T, sr)
        print(f"[render] Saved: {output_path}")
        return True
    except Exception as e:
        print(f"[render] Save failed: {e}")
        return False


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SynthInv V3 — predict Vital parameters from audio")
    p.add_argument("audio",           type=str, help="Input .wav file")
    p.add_argument("--model_name",    type=str, default="convnext-tiny-v2",
                   help=f"Model preset. One of: {list(PRESETS)}")
    p.add_argument("--midi_note",     type=int, default=None,
                   help="MIDI note the sound was played at (extracted from filename if omitted)")
    p.add_argument("--split",         type=int, default=0,
                   help="Split index for mel stats (default: 0)")
    p.add_argument("--no_multiscale", action="store_true")
    p.add_argument("--render",        action="store_true",
                   help="Render predicted params through Vital and save WAV")
    p.add_argument("--output",        type=str, default=None,
                   help="Output path for rendered WAV (default: <input>_predicted.wav)")
    return p.parse_args()


def _midi_from_filename(name: str) -> Optional[int]:
    m = re.search(r'_note(\d+)', name)
    return int(m.group(1)) if m else None


if __name__ == "__main__":
    args    = parse_args()
    wav     = Path(args.audio)

    if not wav.exists():
        print(f"Error: file not found: {wav}")
        sys.exit(1)

    # Resolve MIDI note: CLI arg > filename > default 60
    midi = args.midi_note or _midi_from_filename(wav.name) or 60
    if args.midi_note is None:
        print(f"[inference] MIDI note extracted from filename: {midi}")

    params = run_inference(
        wav_path   = wav,
        model_name = args.model_name,
        split_idx  = args.split,
        midi_note  = midi,
        multiscale = not args.no_multiscale,
    )

    print(f"\nPredicted parameters for: {wav.name}  (MIDI={midi})")
    print("=" * 55)
    for name, value in params.items():
        tag = " [discrete]" if isinstance(value, str) else ""
        print(f"  {name:<35}: {value}{tag}")

    if args.render:
        out = Path(args.output) if args.output else wav.parent / (wav.stem + "_predicted.wav")
        if not render_with_vital(params, midi, out):
            sys.exit(1)
