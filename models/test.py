from __future__ import annotations
import argparse
import numpy as np
import torch
from pathlib import Path
from typing import List, Dict
from torch.utils.data import DataLoader

# --- Import from your project structure ---
from models.models import build_model, get_param_order
from data_pipeline.config.file_paths import SPLITS_DIR

# Import the Dataset and evaluation logic from the training script
from models.train import (
    MelPitchParamDataset, 
    evaluate, 
    collate_pad_time_cnn, 
    collate_pad_time_ast
)

# Robustly define paths relative to this script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

def test_all_splits(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Enable RTX 4090 optimization
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    # --- PATH FIX: Point to the specific model folder ---
    model_dir = CHECKPOINTS_DIR / args.model_name
    
    # Log to a file INSIDE the model folder (e.g., checkpoints/baseline-small/test_results.txt)
    log_path = model_dir / "test_results.txt"
    
    def log(msg: str):
        print(msg)
        # Append mode 'a' ensures we don't lose data if we print multiple lines
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    if not model_dir.exists():
        print(f"Error: Model directory not found at {model_dir}")
        return
    
    # Initialize the log file (overwrite 'w' to start fresh for this run)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"Test Results for Model: {args.model_name}\n")
        f.write(f"==========================================\n")

    log(f"Device: {device}")
    log(f"Reading checkpoints from: {model_dir}")
    log(f"Writing results to: {log_path}")
    
    param_order = get_param_order()
    
    # Select collate function
    if "ast" in args.model_name.lower() or "convnext" in args.model_name.lower():
        collate_fn = collate_pad_time_ast
    else:
        collate_fn = collate_pad_time_cnn

    split_results = []
    
    best_split_idx = -1
    best_split_mae = float('inf')
    best_split_metrics = {}

    # --- LOOP: 0 to 4 (5 splits) ---
    for split_idx in range(5):
        log(f"\n" + "="*40)
        log(f"   TESTING SPLIT {split_idx}")
        log("="*40)

        # 1. Define Paths
        split_dir = SPLITS_DIR / f"split_{split_idx}"
        test_jsonl = split_dir / "test_norm.jsonl"
        
        # Look inside the model subfolder for the checkpoint
        ckpt_path = model_dir / f"best_{args.model_name}_split_{split_idx}.pt"

        # 2. Safety Checks
        if not test_jsonl.exists():
            log(f"[Warning] Test set not found for split {split_idx}. Skipping.")
            continue
        if not ckpt_path.exists():
            log(f"[Warning] Checkpoint not found for split {split_idx}. Skipping.")
            continue

        # 3. Load Data
        try:
            test_ds = MelPitchParamDataset(test_jsonl, param_order)
            test_loader = DataLoader(
                test_ds, batch_size=args.batch_size, shuffle=False,
                num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn,
                prefetch_factor=2, persistent_workers=True
            )
        except Exception as e:
            log(f"Error loading data: {e}")
            continue

        # 4. Load Model
        log(f"Loading checkpoint: {ckpt_path.name}")
        checkpoint = torch.load(ckpt_path, map_location=device)
        
        model = build_model(name=args.model_name)
        model.load_state_dict(checkpoint["model_state"])
        model.to(device)
        
        # 5. Evaluate
        metrics = evaluate(model, test_loader, device, param_order)
        mae = metrics['mae']
        log(f" -> Split {split_idx} Test MAE: {mae:.4f}")
        
        split_results.append(metrics)
        
        if mae < best_split_mae:
            best_split_mae = mae
            best_split_idx = split_idx
            best_split_metrics = metrics

    if not split_results:
        log("\nNo splits were tested.")
        return

    # --- 1. Scientific Report ---
    log("\n" + "="*40)
    log("   SCIENTIFIC AGGREGATE (Robustness)")
    log("="*40)
    
    maes = [r['mae'] for r in split_results]
    mean_mae = np.mean(maes)
    std_mae = np.std(maes)
    
    log(f"Overall Test Performance ({len(split_results)} splits):")
    log(f"Average MAE: {mean_mae:.4f} ± {std_mae:.4f}")

    # --- 2. Production Report ---
    log("\n" + "="*40)
    log(f"   WINNER: SPLIT {best_split_idx}")
    log(f"   (This is the model you should use for the final app)")
    log("="*40)
    
    log(f"Best Split Test MAE: {best_split_mae:.4f}")
    log("\nPer-Parameter Performance (Best Split):")
    
    param_keys = [k for k in best_split_metrics.keys() if k.startswith("mae/")]
    for k in param_keys:
        val = best_split_metrics[k]
        name = k.replace("mae/", "")
        log(f"  {name:<30}: {val:.4f}")

    log("="*40)
    log(f"Results saved to: {log_path}")

def parse_args():
    p = argparse.ArgumentParser(description="Test trained models across splits.")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--model_name", type=str, default="baseline-small")
    return p.parse_args()

if __name__ == "__main__":
    test_all_splits(parse_args())