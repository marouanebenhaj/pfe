from __future__ import annotations
import argparse
import json
import re
import math
import numpy as np
import torch
import librosa
import soundfile as sf
import logging
from pathlib import Path
from pedalboard import load_plugin
from mido import Message

# --- Import Model ---
try:
    from models.models import build_model, get_param_order
except ImportError:
    from .models import build_model, get_param_order

# --- CONFIGURATION ---
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent 

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
SPLITS_BASE_DIR = PROJECT_ROOT / "data_pipeline" / "data" / "splits"
DISCRETE_VALS_DIR = PROJECT_ROOT / "data_pipeline" / "data" / "parameters" / "discrete_values"
TEST_DATA_DIR = PROJECT_ROOT / "testData"
OUTPUT_BASE_DIR = PROJECT_ROOT / "inference_results"

VITAL_VST3_PATH = "C:/Program Files/Common Files/VST3/Vital.vst3"
VITAL_PRESET_PATH = PROJECT_ROOT / "vital_moog_style.vstpreset"

EPS_TIME = 1e-4

STRING_PARAMETERS = [
    "envelope_1_attack", "envelope_1_decay",
    "envelope_2_attack", "envelope_2_decay",
    "filter_1_cutoff", "oscillator_1_unison_voices"
]
TRANSPOSE_PARAM = "oscillator_2_transpose"

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

# --- LOAD ASSETS ---
def get_split_assets(split_idx: int):
    split_dir = SPLITS_BASE_DIR / f"split_{split_idx}"
    stats_path = split_dir / "norm_stats.json.npz"
    scaler_path = split_dir / "param_scalers.json"
    
    if not stats_path.exists() or not scaler_path.exists():
        raise FileNotFoundError(f"Missing assets in {split_dir}")
    
    with np.load(stats_path, allow_pickle=True) as stats:
        keys = stats.files
        mean_key = next((k for k in keys if "mean" in k), None)
        std_key = next((k for k in keys if "std" in k), None)
        mean, std = stats[mean_key], stats[std_key]
        
    with open(scaler_path, "r") as f:
        scalers = json.load(f)
    return mean, std, scalers

def load_discrete_values_list(param_name: str) -> list[str]:
    file_path = DISCRETE_VALS_DIR / f"{param_name}_values.json"
    if not file_path.exists(): return []
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        return data.get("values", data) if isinstance(data, dict) else data

def parse_vital_string_to_float(s: str) -> float:
    match = re.search(r"^-?\d+(\.\d+)?([eE][+-]?\d+)?", str(s))
    return float(match.group()) if match else 0.0

# --- LOGIC ---
def normalize_pitch(midi_note: int, scalers: dict) -> float:
    cfg = scalers["pitch"]
    pmin, pmax = float(cfg["min"]), float(cfg["max"])
    return float(np.clip((midi_note - pmin) / (pmax - pmin), 0.0, 1.0))

def denormalize_param_real_value(raw_norm: float, param_name: str, scalers: dict) -> float:
    if param_name not in scalers["parameters"]: return float(raw_norm)
    cfg = scalers["parameters"][param_name]
    xmin, xmax = float(cfg["min"]), float(cfg["max"])
    scale_type = cfg.get("scale", "linear").lower()

    if scale_type == "linear":
        return xmin + raw_norm * (xmax - xmin)
    elif scale_type == "log10":
        xmin_eff = max(xmin, EPS_TIME)
        xmax_eff = max(xmax, EPS_TIME)
        zmin, zmax = math.log10(xmin_eff), math.log10(xmax_eff)
        z = zmin + raw_norm * (zmax - zmin)
        return float(10 ** z)
    return float(raw_norm)

def get_closest_discrete_string(real_value: float, param_name: str) -> str:
    valid_strings = load_discrete_values_list(param_name)
    if not valid_strings: return str(real_value)
    valid_floats = np.array([parse_vital_string_to_float(s) for s in valid_strings])
    idx = (np.abs(valid_floats - real_value)).argmin()
    return valid_strings[idx]

def get_closest_transpose_float(real_value: float) -> float:
    valid_integers = [-24, -12, -7, -5, 0, 5, 7, 12, 24]
    return float(min(valid_integers, key=lambda x: abs(x - real_value)))

def extract_midi_from_filename(filename: str) -> int:
    match = re.search(r'note(\d+)', filename.lower())
    return int(match.group(1)) if match else 60 

def synthesize_audio(vst_params, note, model_name, split_idx, filename):
    try:
        vst = load_plugin(str(VITAL_VST3_PATH))
        if VITAL_PRESET_PATH.exists(): vst.load_preset(str(VITAL_PRESET_PATH))
        
        logger.info(f"\n🎹 {filename} (MIDI: {note})")
        for k, v in vst_params.items():
            if hasattr(vst, k):
                try:
                    setattr(vst, k, v)
                    val_display = f"{v:.4f}" if isinstance(v, float) else v
                    print(f"   Set {k:<28}: {val_display}")
                except Exception: pass

        msgs = [Message('note_on', note=note, velocity=100, time=0),
                Message('note_off', note=note, velocity=0, time=3.0)]
        audio = vst(msgs, duration=4.0, sample_rate=44100)
        
        out_dir = OUTPUT_BASE_DIR / model_name / f"split_{split_idx}"
        out_dir.mkdir(parents=True, exist_ok=True)
        sf.write(out_dir / f"resynth_{filename}", audio.T, 44100)
        logger.info(f"✅ Saved.")
    except Exception as e:
        logger.error(f"❌ Synth Error: {e}")

# --- MAIN ---
def run_pipeline(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)
    
    model_dir = CHECKPOINTS_DIR / args.model_name
    if not model_dir.exists():
        print(f"❌ Model dir not found: {model_dir}")
        return

    # Checkpoints loop
    found_any = False
    for ckpt_path in model_dir.glob("*.pt"):
        match = re.search(r'best_(.*)_split_(\d+)', ckpt_path.stem)
        if not match: continue
        
        model_arch = match.group(1)
        split_idx = int(match.group(2))
        
        # --- FILTER: Run only the requested split ---
        if split_idx != args.split_idx: continue 
        
        found_any = True
        print(f"\n🚀 RUNNING: {model_arch} | Split {split_idx}")
        
        try:
            mel_mean, mel_std, scalers = get_split_assets(split_idx)
            model = build_model(model_arch)
            checkpoint = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(checkpoint["model_state"])
            model.to(device).eval()
        except Exception as e:
            print(f"❌ Load Error: {e}")
            continue

        audio_files = list(TEST_DATA_DIR.glob("*.wav"))
        for audio_path in audio_files:
            midi_note = extract_midi_from_filename(audio_path.name)
            
            # --- PREPROCESSING ---
            y, sr = librosa.load(audio_path, sr=44100)
            mel = librosa.feature.melspectrogram(
                y=y, sr=sr, n_mels=128, n_fft=2048, hop_length=512,
                fmin=20.0, fmax=None, power=2.0
            )
            mel_db = librosa.power_to_db(mel, ref=np.max)
            norm_mel = (mel_db - mel_mean[:, None]) / (mel_std[:, None] + 1e-6)
            mel_tensor = torch.from_numpy(norm_mel).unsqueeze(0).unsqueeze(0).to(device)
            
            # --- AST PADDING (Time to 224, Freq stays 128) ---
            target_t = 224
            if "ast" in model_arch or "convnext" in model_arch:
                if mel_tensor.shape[-1] < target_t:
                    # Pad time dimension only
                    min_val = norm_mel.min()
                    mel_tensor = torch.nn.functional.pad(mel_tensor, (0, target_t - mel_tensor.shape[-1]), value=min_val)
                else:
                    mel_tensor = mel_tensor[..., :target_t]
            
            norm_pitch_val = normalize_pitch(midi_note, scalers)
            pitch_tensor = torch.tensor([[norm_pitch_val]], dtype=torch.float32).to(device)

            with torch.no_grad():
                pred_norm_params = model(mel_tensor, pitch_tensor).cpu().numpy()[0]

            vst_params = {}
            param_order = get_param_order()
            
            for i, param_name in enumerate(param_order):
                real_val = denormalize_param_real_value(float(pred_norm_params[i]), param_name, scalers)
                
                if param_name in STRING_PARAMETERS:
                    vst_params[param_name] = get_closest_discrete_string(real_val, param_name)
                elif param_name == TRANSPOSE_PARAM:
                    vst_params[param_name] = get_closest_transpose_float(real_val)
                else:
                    vst_params[param_name] = float(real_val)

            synthesize_audio(vst_params, midi_note, model_arch, split_idx, audio_path.name)

    if not found_any:
        print(f"❌ No checkpoint found for {args.model_name} split {args.split_idx}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="ast-small")
    parser.add_argument("--split_idx", type=int, default=0, help="Which split to use for inference")
    run_pipeline(parser.parse_args())