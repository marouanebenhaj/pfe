from __future__ import annotations
import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# --- Your modules ---
try:
    from newModels.models import build_model, get_param_order, count_parameters
    from data_pipeline.config.file_paths import SPLITS_DIR
except ImportError:
    from newModels import build_model, get_param_order, count_parameters
    from data_pipeline.config.file_paths import SPLITS_DIR

# --- PATH SETUP ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

# ------------- Seeding -------------
def seed_everything(seed: int):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True 

# ------------- Dataset -------------
def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s: continue
            rows.append(json.loads(s))
    return rows

class MelPitchParamDataset(Dataset):
    def __init__(self, jsonl_path: Path, param_order: List[str]):
        self.rows = _read_jsonl(jsonl_path)
        self.param_order = param_order
        if len(self.rows) == 0:
            raise RuntimeError(f"No rows found in {jsonl_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        raw_path = r.get("spectrogram_norm_path") or r.get("norm_spec_path")
        if raw_path is None:
            raise KeyError(f"Missing spec path in row {idx}")
        
        # --- PATH RE-ANCHORING LOGIC ---
        spec_path = Path(raw_path)
        
        # 1. Check if absolute path exists (Old way)
        if not spec_path.exists():
            # 2. Try to find relative to current project
            parts = spec_path.parts
            if "data_pipeline" in parts:
                start_idx = parts.index("data_pipeline")
                relative_parts = parts[start_idx:]
                spec_path = PROJECT_ROOT.joinpath(*relative_parts)
        
        if not spec_path.exists():
            raise FileNotFoundError(f"File not found via absolute or relative path: {spec_path}")
        # ---------------------------------
        
        # Load spectrogram [128, T]
        spec = np.load(spec_path).astype(np.float32)
        mel = torch.from_numpy(spec).unsqueeze(0) # [1, 128, T]

        pitch = torch.tensor([float(r["pitch_norm"])], dtype=torch.float32)
        params = r["normalized_params"]
        y = torch.tensor([float(params[k]) for k in self.param_order], dtype=torch.float32)

        return mel, pitch, y

# ------------- OPTIMIZED COLLATE FUNCTIONS -------------

def collate_pad_time_cnn(batch):
    mels, pitches, ys = zip(*batch)
    lengths = torch.tensor([m.shape[-1] for m in mels], dtype=torch.long)
    max_T = int(lengths.max().item())
    padded = []
    for m in mels:
        T = m.shape[-1]
        if T < max_T: m = F.pad(m, (0, max_T - T))
        padded.append(m)
    return torch.stack(padded), torch.stack(pitches), torch.stack(ys), lengths

def collate_pad_time_ast(batch):
    mels, pitches, ys = zip(*batch)
    target_time = 224
    padded = []
    for m in mels:
        T = m.shape[-1]
        if T < target_time:
            min_val = m.min()
            m = F.pad(m, (0, target_time - T), value=min_val)
        elif T > target_time:
            m = m[..., :target_time]
        padded.append(m)
    return torch.stack(padded), torch.stack(pitches), torch.stack(ys), None

# ------------- Metrics & Training -------------
@torch.no_grad()
def evaluate(model, loader, device, param_order):
    model.eval()
    mae_sum = 0.0
    n = 0
    per_param_sum = torch.zeros(len(param_order), device=device)

    for mel, pitch, y, _ in loader:
        mel, pitch, y = mel.to(device), pitch.to(device), y.to(device)
        y_hat = model(mel, pitch)
        diff = (y_hat - y).abs()
        mae_sum += diff.mean().item() * mel.size(0)
        per_param_sum += diff.mean(dim=0) * mel.size(0)
        n += mel.size(0)

    out = {"mae": mae_sum / max(1, n)}
    per_param = (per_param_sum / max(1, n)).detach().cpu().tolist()
    for name, v in zip(param_order, per_param):
        out[f"mae/{name}"] = v
    return out

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Handle naming safely
    # Base name + ablation flag + experiment tag
    suffix = ""
    if args.no_pitch:
        suffix += "_no_pitch"
    
    if args.experiment_name:
        suffix += f"_{args.experiment_name}"
    
    # Example: checkpoints/convnext-tiny_sin_embed
    model_save_dir = CHECKPOINTS_DIR / (args.model_name + suffix)
    
    model_save_dir.mkdir(parents=True, exist_ok=True)
    log_path = model_save_dir / "training_log.txt"
    
    def log(msg):
        print(msg)
        with open(log_path, "a", encoding="utf-8") as f: f.write(msg + "\n")

    with open(log_path, "w", encoding="utf-8") as f:
        f.write(f"Training {args.model_name}{suffix}\n=================\n")
        f.write(f"Pitch MLP Active: {not args.no_pitch}\n")
        f.write(f"Experiment Tag: {args.experiment_name}\n")

    log(f"Device: {device} | Checkpoints: {model_save_dir}")
    param_order = get_param_order()

    # Use Optimized Collate if AST/ConvNeXt
    if "ast" in args.model_name.lower() or "convnext" in args.model_name.lower():
        log("✅ Using Optimized AST Collate (128x224, No Vertical Padding)")
        collate_fn = collate_pad_time_ast
    else:
        log("ℹ️ Using CNN Collate")
        collate_fn = collate_pad_time_cnn

    for split_idx in range(5): 
        seed_everything(args.seed + split_idx)
        log(f"\n--- Split {split_idx} ---")
        
        split_dir = SPLITS_DIR / f"split_{split_idx}"
        TRAIN_JSONL = split_dir / "train_norm.jsonl"
        EVAL_JSONL = split_dir / "eval_norm.jsonl"
        
        if not TRAIN_JSONL.exists(): continue

        train_loader = DataLoader(MelPitchParamDataset(TRAIN_JSONL, param_order), 
                                  batch_size=args.batch_size, shuffle=True, 
                                  num_workers=args.num_workers, pin_memory=True, 
                                  collate_fn=collate_fn, persistent_workers=True)
        
        eval_loader = DataLoader(MelPitchParamDataset(EVAL_JSONL, param_order), 
                                 batch_size=args.batch_size, shuffle=False, 
                                 num_workers=args.num_workers, pin_memory=True, 
                                 collate_fn=collate_fn, persistent_workers=True)

        # Build Model (Pass use_pitch flag)
        model = build_model(args.model_name, use_pitch=(not args.no_pitch)).to(device)
        
        total_params, trainable_params = count_parameters(model)
        if split_idx == 0:
            log(f"Total Parameters: {total_params:,}")
            log(f"Trainable Parameters: {trainable_params:,}")
            log(f"Pitch MLP: {not args.no_pitch}")

        # Optimization Setup
        if "ast" in args.model_name.lower() or "convnext" in args.model_name.lower():
            backbone = list(model.mel.vit.parameters()) if hasattr(model.mel, 'vit') else list(model.mel.convnext.parameters())
            head_params = list(model.head.parameters())
            
            # Only add pitch params if they exist
            if not args.no_pitch and hasattr(model, 'pitch') and model.pitch is not None:
                head_params += list(model.pitch.parameters())
                
            opt = torch.optim.AdamW([
                {'params': backbone, 'lr': args.lr * 0.1}, 
                {'params': head_params, 'lr': args.lr}
            ], weight_decay=args.weight_decay)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

        scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs, 
                                                        steps_per_epoch=len(train_loader), pct_start=0.3)
        loss_fn = nn.SmoothL1Loss(beta=0.02)
        scaler = torch.amp.GradScaler('cuda', enabled=(device.type == "cuda"))
        
        best_mae = float("inf")

        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss, seen = 0.0, 0
            
            for mel, pitch, y, _ in train_loader:
                mel, pitch, y = mel.to(device), pitch.to(device), y.to(device)
                
                with torch.amp.autocast('cuda', enabled=(device.type == "cuda")):
                    loss = loss_fn(model(mel, pitch), y)

                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                scheduler.step()

                total_loss += loss.item() * mel.size(0)
                seen += mel.size(0)

            eval_res = evaluate(model, eval_loader, device, param_order)
            log(f"Split {split_idx} Ep {epoch}: Train={total_loss/seen:.4f} Eval={eval_res['mae']:.4f}")

            if eval_res['mae'] < best_mae:
                best_mae = eval_res['mae']
                torch.save({"model_state": model.state_dict(), "eval_mae": best_mae}, 
                           model_save_dir / f"best_{args.model_name}_split_{split_idx}.pt")
                log(f"  Saved Best: {best_mae:.4f}")

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model_name", type=str, default="ast-small") 
    p.add_argument("--no_pitch", action="store_true", help="Disable Pitch MLP")
    p.add_argument("--experiment_name", type=str, default="", help="Optional tag to append to the checkpoint folder (e.g. 'sin_embed')")
    return p.parse_args()

if __name__ == "__main__":
    train(parse_args())