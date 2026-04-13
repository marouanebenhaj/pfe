from __future__ import annotations
import argparse
import numpy as np
import torch
from pathlib import Path
from typing import List, Dict
from torch.utils.data import DataLoader

# --- Import from your project structure ---
try:
    from newModels.models import build_model, get_param_order
    from data_pipeline.config.file_paths import SPLITS_DIR
    from newModels.train import (
        MelPitchParamDataset, 
        evaluate, 
        collate_pad_time_cnn, 
        collate_pad_time_ast
    )
except ImportError:
    # Fallback for running as module
    from .models import build_model, get_param_order
    from .train import (
        MelPitchParamDataset, 
        evaluate, 
        collate_pad_time_cnn, 
        collate_pad_time_ast
    )
    from data_pipeline.config.file_paths import SPLITS_DIR

# Robustly define paths relative to this script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

def test_all_splits(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    # --- PATH LOGIC FIX ---
    # Construct the folder name exactly how train.py did
    folder_suffix = f"_{args.experiment_name}" if args.experiment_name else ""
    folder_name = args.model_name + folder_suffix
    
    model_dir = CHECKPOINTS_DIR / folder_name
    
    log_path = model_dir / "test_results.txt"
    
    def log(msg: str):
        print(msg)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    if not model_dir.exists():
        print(f"❌ Error: Model directory not found at {model_dir}")
        print(f"   Did you forget the --experiment_name argument?")
        return
    
    # Initialize log file
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"Test Results for Model: {args.model_name} (Exp: {args.experiment_name})\n")
        f.write(f"==========================================\n")

    log(f"Device: {device}")
    log(f"Reading checkpoints from: {model_dir}")
    
    param_order = get_param_order()
    
    # Select collate function
    if "ast" in args.model_name.lower() or "convnext" in args.model_name.lower():
        collate_fn = collate_pad_time_ast
    else:
        collate_fn = collate_pad_time_cnn

    split_results = []
    best_split_mae = float('inf')
    best_split_idx = -1
    best_split_metrics = {}

    # --- LOOP: 0 to 4 (5 splits) ---
    for split_idx in range(5):
        # 1. Define Paths
        split_dir = SPLITS_DIR / f"split_{split_idx}"
        test_jsonl = split_dir / "test_norm.jsonl"
        
        # NOTE: train.py saves files as "best_{model_name}_split_{i}.pt" 
        # (It does NOT include the experiment suffix in the filename, only the folder)
        ckpt_path = model_dir / f"best_{args.model_name}_split_{split_idx}.pt"

        # 2. Safety Checks
        if not test_jsonl.exists():
            continue # Silent skip for missing splits (if dataset incomplete)
            
        if not ckpt_path.exists():
            log(f"⚠️ Checkpoint for Split {split_idx} not found. Skipping.")
            continue

        log(f"\nTesting Split {split_idx}...")

        # 3. Load Data
        test_ds = MelPitchParamDataset(test_jsonl, param_order)
        test_loader = DataLoader(
            test_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
            persistent_workers=True
        )

        # 4. Load Model
        # We build the base model name (e.g. "convnext-tiny") so the factory works
        checkpoint = torch.load(ckpt_path, map_location=device)
        model = build_model(name=args.model_name, use_pitch=(not args.no_pitch))
        model.load_state_dict(checkpoint["model_state"])
        model.to(device)
        
        # 5. Evaluate
        metrics = evaluate(model, test_loader, device, param_order)
        mae = metrics['mae']
        log(f" -> MAE: {mae:.4f}")
        
        split_results.append(metrics)
        
        if mae < best_split_mae:
            best_split_mae = mae
            best_split_idx = split_idx
            best_split_metrics = metrics

    if not split_results:
        log("\n❌ No valid checkpoints or test sets found.")
        return

    # --- Report ---
    log("\n" + "="*40)
    log(f"   RESULTS: {folder_name}")
    log("="*40)
    
    maes = [r['mae'] for r in split_results]
    log(f"Average Test MAE: {np.mean(maes):.4f} ± {np.std(maes):.4f}")
    log(f"Best Split: {best_split_idx} ({best_split_mae:.4f})")
    
    log("\nDetailed Breakdown (Best Split):")
    for k, v in best_split_metrics.items():
        if k.startswith("mae/"):
            clean_name = k.replace("mae/", "")
            log(f" {clean_name:<30}: {v:.4f}")

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--model_name", type=str, default="convnext-tiny")
    p.add_argument("--experiment_name", type=str, default="", help="Must match the tag used in training (e.g. sin_embed_44k)")
    p.add_argument("--no_pitch", action="store_true", help="Set this ONLY if you trained with --no_pitch")
    return p.parse_args()

if __name__ == "__main__":
    test_all_splits(parse_args())