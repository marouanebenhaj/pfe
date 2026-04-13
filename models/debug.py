from __future__ import annotations
import json
import re
import torch
import numpy as np
import librosa
import argparse
import math  # <--- Added math import
from pathlib import Path

# --- Import models ---
try:
    from models.models import build_model, get_param_order
except ImportError:
    from .models import build_model, get_param_order

# --- PATH SETUP ---
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent 

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
SPLITS_BASE_DIR = PROJECT_ROOT / "data_pipeline" / "data" / "splits"
TEST_DATA_DIR = PROJECT_ROOT / "testData"

# Constants
EPS_TIME = 1e-4

def extract_midi_from_filename(filename: str) -> int:
    match = re.search(r'note(\d+)', filename.lower())
    return int(match.group(1)) if match else 60 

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

# --- DENORMALIZATION HELPER ---
def denormalize_value(raw_norm: float, cfg: dict) -> float:
    """Handles both Linear and Log10 denormalization."""
    xmin = float(cfg['min'])
    xmax = float(cfg['max'])
    scale_type = cfg.get("scale", "linear").lower()

    if scale_type == "linear":
        return xmin + raw_norm * (xmax - xmin)
    
    elif scale_type == "log10":
        # Inverse of Log10 normalization
        xmin_eff = max(xmin, EPS_TIME)
        xmax_eff = max(xmax, EPS_TIME)
        zmin = math.log10(xmin_eff)
        zmax = math.log10(xmax_eff)
        
        # z = zmin + norm * range
        z = zmin + raw_norm * (zmax - zmin)
        return float(10 ** z)
    
    else:
        return float(raw_norm)

def run_debug_inference(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Locate Checkpoints
    model_ckpt_dir = CHECKPOINTS_DIR / args.model_name
    if not model_ckpt_dir.exists():
        print(f"❌ Error: Model folder not found at {model_ckpt_dir}")
        return

    checkpoint_files = [f for f in model_ckpt_dir.glob("*.pt") if f.suffix == '.pt']
    if not checkpoint_files:
        print(f"❌ No checkpoints found in {model_ckpt_dir}")
        return

    # 2. Locate Audio
    audio_files = list(TEST_DATA_DIR.glob("*.wav"))
    if not audio_files:
        print(f"❌ No audio files found in {TEST_DATA_DIR}")
        return

    # 3. Process Checkpoints (Targeting Split 1 as the winner)
    for ckpt_path in checkpoint_files:
        match = re.search(r'best_(.*)_split_(\d+)', ckpt_path.stem)
        if not match: continue
        
        model_type_from_file = match.group(1) 
        split_idx = int(match.group(2))
        
        # Only check the "Winner" split (Split 1)
        if split_idx != 1: 
             continue

        print(f"\n" + "="*60)
        print(f"🔎 DEBUGGING MODEL: {model_type_from_file.upper()} | SPLIT: {split_idx}")
        print("="*60)

        # Load Model & Assets
        try:
            mel_mean, mel_std, param_scalers = get_split_assets(split_idx)
            checkpoint = torch.load(ckpt_path, map_location=device)
            model = build_model(model_type_from_file)
            model.load_state_dict(checkpoint["model_state"])
            model.to(device).eval()
        except Exception as e:
            print(f"⚠️ Error loading resources: {e}")
            continue

        # 4. Process Each Audio File
        for audio_path in audio_files:
            midi_note = extract_midi_from_filename(audio_path.name)
            y, sr = librosa.load(audio_path, sr=44100)
            
            # --- Preprocessing (fmin=20.0 MATCHED) ---
            mel = librosa.feature.melspectrogram(
                y=y, sr=sr, n_mels=128, n_fft=2048, hop_length=512,
                fmin=20.0, fmax=None, power=2.0
            )
            mel_db = librosa.power_to_db(mel, ref=np.max)
            norm_mel = (mel_db - mel_mean[:, None]) / (mel_std[:, None] + 1e-6)
            
            mel_tensor = torch.from_numpy(norm_mel).unsqueeze(0).unsqueeze(0).to(device)
            
            # Padding for CNN/AST
            if "ast" in model_type_from_file or "convnext" in model_type_from_file:
                target_t = 224
                if mel_tensor.shape[-1] < target_t:
                    mel_tensor = torch.nn.functional.pad(mel_tensor, (0, target_t - mel_tensor.shape[-1]))
                else:
                    mel_tensor = mel_tensor[..., :target_t]

            pitch_norm = torch.tensor([[midi_note / 127.0]], dtype=torch.float32).to(device)

            # --- Prediction ---
            with torch.no_grad():
                pred_params = model(mel_tensor, pitch_norm).cpu().numpy()[0]

            print(f"\n🎵 File: {audio_path.name} (MIDI: {midi_note})")
            print(f"{'-'*45}")
            print(f"{'PARAMETER':<30} | {'VALUE':<15}")
            print(f"{'-'*45}")

            # --- Denormalization & Logging ---
            param_order = get_param_order()
            for i, name in enumerate(param_order):
                cfg = param_scalers["parameters"][name]
                raw_norm = float(pred_params[i])
                
                # --- FIX: USE CORRECT DENORMALIZATION FUNCTION ---
                raw_val = denormalize_value(raw_norm, cfg)
                # -------------------------------------------------
                
                # Special formatting for clarity
                val_str = f"{raw_val:.6f}"
                
                if "attack" in name or "decay" in name:
                    val_str += " s"
                elif "cutoff" in name:
                    val_str = f"{raw_val:.2f} semitones"
                elif "transpose" in name:
                    val_str = f"{int(round(raw_val))} (semi)"
                elif "unison_voices" in name:
                    val_str = f"{int(round(raw_val))}v"

                print(f"{name:<30} | {val_str}")
            print(f"{'-'*45}")

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="baseline-small")
    return parser.parse_args()

if __name__ == "__main__":
    run_debug_inference(parse_args())