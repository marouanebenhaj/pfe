from __future__ import annotations
import json
import re
import torch
import numpy as np
import librosa
import argparse
from pathlib import Path

# --- Imports ---
try:
    from models.models import build_model
except ImportError:
    from .models import build_model

# --- PATHS ---
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent 
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
SPLITS_BASE_DIR = PROJECT_ROOT / "data_pipeline" / "data" / "splits"
TEST_DATA_DIR = PROJECT_ROOT / "testData"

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

def run_diagnose(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Model (Split 1)
    model_ckpt_dir = CHECKPOINTS_DIR / args.model_name
    checkpoint_files = [f for f in model_ckpt_dir.glob("*.pt") if f.suffix == '.pt']
    
    # Find Split 1
    ckpt_path = next((f for f in checkpoint_files if "split_1" in f.name), None)
    if not ckpt_path:
        print("❌ Could not find Split 1 checkpoint.")
        return

    print(f"\n🔍 DIAGNOSING: {ckpt_path.name}")
    
    # Load Assets
    mel_mean, mel_std, param_scalers = get_split_assets(1)
    checkpoint = torch.load(ckpt_path, map_location=device)
    model = build_model(args.model_name)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    # 2. Load Audio
    audio_files = list(TEST_DATA_DIR.glob("*.wav"))
    if not audio_files: return

    # Process first file only
    audio_path = audio_files[0]
    print(f"🎵 Audio File: {audio_path.name}")
    
    y, sr = librosa.load(audio_path, sr=44100)
    duration = len(y) / sr
    print(f"   Duration: {duration:.2f} seconds")

    # 3. Generate Spectrogram
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=128, n_fft=2048, hop_length=512, 
        fmin=20.0, fmax=None, power=2.0
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    
    # Normalize
    norm_mel = (mel_db - mel_mean[:, None]) / (mel_std[:, None] + 1e-6)
    
    print("\n📊 SPECTROGRAM STATS (Input to Model)")
    print(f"   Min Value:  {norm_mel.min():.4f} (Should be roughly -2 to -3)")
    print(f"   Max Value:  {norm_mel.max():.4f} (Should be roughly +2 to +3)")
    print(f"   Mean Value: {norm_mel.mean():.4f} (Should be close to 0.0)")
    
    # Prepare Tensor
    mel_tensor = torch.from_numpy(norm_mel).unsqueeze(0).unsqueeze(0).to(device)
    
    # Check Padding Effect
    target_t = 224
    current_t = mel_tensor.shape[-1]
    
    if current_t < target_t:
        print(f"\n⚠️ PADDING DETECTED: {current_t} frames -> {target_t} frames")
        # Standard Zero Padding
        padded_zero = torch.nn.functional.pad(mel_tensor, (0, target_t - current_t), value=0.0)
        
        # "Silence" Padding (Min Value)
        min_val = norm_mel.min()
        padded_min = torch.nn.functional.pad(mel_tensor, (0, target_t - current_t), value=min_val)
        
        # Predict on BOTH to compare
        print("   Running prediction on ZERO padding vs MIN padding...")
        pitch = torch.tensor([[60/127.0]], dtype=torch.float32).to(device)
        
        with torch.no_grad():
            pred_zero = model(padded_zero, pitch).cpu().numpy()[0]
            pred_min = model(padded_min, pitch).cpu().numpy()[0]
            
        print("\n⚡ RESULT COMPARISON (Normalized 0.0-1.0)")
        print(f"{'PARAM':<25} | {'ZERO PAD':<10} | {'MIN PAD':<10} | {'SCALER MAX'}")
        print("-" * 65)
        
        # Check Envelope 1 Attack specifically
        idx_atk = 8 # Usually index 8 based on previous logs, finding dynamically below
        
        keys = list(param_scalers["parameters"].keys())
        # Re-sort keys to match training order if needed, but assuming dict order here for now
        # Better to rely on model output index
        
        # We need the order used in training. Assuming 'get_param_order' utility:
        from models.models import get_param_order
        param_order = get_param_order()
        
        for i, name in enumerate(param_order):
            if "attack" in name:
                cfg = param_scalers["parameters"][name]
                print(f"{name:<25} | {pred_zero[i]:.4f}     | {pred_min[i]:.4f}     | {cfg['max']}")

    else:
        print("   No padding needed (File is long enough).")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="baseline-small")
    run_diagnose(parser.parse_args())