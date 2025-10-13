from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# --- Your modules ---
from models.models import build_model, get_param_order, count_parameters
from data_pipeline.config.file_paths import TRAIN_DIR, TEST_EVAL_DIR, BASE_DIR

# These files are produced by your step10 normalization
TRAIN_NORM_JSONL = Path(TRAIN_DIR) / "train_norm.jsonl"
EVAL_NORM_JSONL  = Path(TEST_EVAL_DIR) / "eval_norm.jsonl"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
# ------------- Dataset -------------
def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s: 
                continue
            rows.append(json.loads(s))
    return rows

class MelPitchParamDataset(Dataset):
    """
    Expects rows like:
      {
        "spectrogram_norm_path": "..._norm.npy",  # [128, T] float32
        "pitch_norm": 0.xx,                     # scalar in [0,1]
        "normalized_params": {<param_name>: v}    # each in [0,1]
      }
    """
    def __init__(self, jsonl_path: Path, param_order: List[str]):
        self.rows = _read_jsonl(jsonl_path)
        self.param_order = param_order
        if len(self.rows) == 0:
            raise RuntimeError(f"No rows found in {jsonl_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        spec_path = r.get("spectrogram_norm_path") or r.get("norm_spec_path") or r.get("mel_norm_path")
        if spec_path is None:
            raise KeyError("Missing spectrogram_norm_path in JSONL row.")
        spec = np.load(spec_path).astype(np.float32)  # [128, T]

        # to tensor [1, 128, T] for CNN (add channel dim)
        mel = torch.from_numpy(spec).unsqueeze(0)     # [1, 128, T]

        # pitch scalar -> [1]
        pitch = torch.tensor([float(r["pitch_norm"])], dtype=torch.float32)

        # target vector in canonical order -> [15]
        params = r["normalized_params"]
        y = torch.tensor([float(params[k]) for k in self.param_order], dtype=torch.float32)

        return mel, pitch, y

# The collate functions
# --------------------

def collate_pad_time_cnn(batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """
    Pads mel tensors on the time dimension (last dim) for CNN.
    Input mel shape: [1, 128, T]
    Returns:
      mel:   [B, 1, 128, max_T]
      pitch: [B, 1]
      y:     [B, 15]
      lengths: [B]
    """
    mels, pitches, ys = zip(*batch)
    lengths = torch.tensor([m.shape[-1] for m in mels], dtype=torch.long)
    max_T = int(lengths.max().item())

    padded = []
    for m in mels:
        T = m.shape[-1]
        if T < max_T:
            pad = (0, max_T - T)
            m = F.pad(m, pad)
        padded.append(m)

    mel = torch.stack(padded, dim=0)
    pitch = torch.stack(pitches, dim=0)
    y = torch.stack(ys, dim=0)
    return mel, pitch, y, lengths

# The collate functions
# --------------------

def collate_pad_time_ast(batch: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """
    Pads mel tensors to a consistent shape (224x224) for the AST model.
    Input mel shape: [1, 128, T]
    Returns:
      mel:   [B, 1, 224, 224]
      pitch: [B, 1]
      y:     [B, 15]
      lengths: [B]
    """
    mels, pitches, ys = zip(*batch)
    
    # We will pad both height and width to 224, a common ViT input size.
    vit_height = 224
    vit_width = 224

    padded = []
    for m in mels:
        T = m.shape[-1]
        
        # Pad the time dimension (width) to vit_width (224)
        if T < vit_width:
            pad_time = (0, vit_width - T)
            m = F.pad(m, pad_time)
        elif T > vit_width:
            # If the sample is too long, crop it
            m = m[..., :vit_width]
        
        # Pad the frequency dimension (height) to vit_height (224)
        mel_height = m.shape[-2]
        if mel_height < vit_height:
            pad_height = (0, 0, 0, vit_height - mel_height)
            m = F.pad(m, pad_height)
        
        padded.append(m)

    mel = torch.stack(padded, dim=0)
    pitch = torch.stack(pitches, dim=0)
    y = torch.stack(ys, dim=0)
    return mel, pitch, y, None # Returning None for lengths as they are no longer needed
# ------------- Metrics -------------
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, param_order: List[str]) -> Dict[str, float]:
    model.eval()
    mae_sum = 0.0
    n = 0
    per_param_sum = torch.zeros(len(param_order), device=device)

    for mel, pitch, y, _ in loader:
        mel, pitch, y = mel.to(device), pitch.to(device), y.to(device)
        y_hat = model(mel, pitch)
        # MAE
        diff = (y_hat - y).abs()
        mae_sum += diff.mean().item() * mel.size(0)
        per_param_sum += diff.mean(dim=0)
        n += mel.size(0)

    out = {"mae": mae_sum / max(1, n)}
    per_param = (per_param_sum / max(1, n)).detach().cpu().tolist()
    for name, v in zip(param_order, per_param):
        out[f"mae/{name}"] = v
    return out

# ------------- Training -------------
def train(args):
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    param_order = get_param_order()

    # Select the correct collate function based on the model name
    if "ast" in args.model_name.lower() or "convnext" in args.model_name.lower():
        collate_fn = collate_pad_time_ast
    else:
        collate_fn = collate_pad_time_cnn
    
    # Datasets / loaders
    train_ds = MelPitchParamDataset(TRAIN_NORM_JSONL, param_order)
    eval_ds = MelPitchParamDataset(EVAL_NORM_JSONL, param_order)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn
    )
    eval_loader = DataLoader(
        eval_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, collate_fn=collate_fn
    )

    # Model
    model = build_model(args.model_name)
    model = model.to(device)

    # Count and save parameters
    total_params, trainable_params = count_parameters(model)
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")

    # Save to a text file
    param_file_path = CHECKPOINTS_DIR / "model_parameters.txt"
    with open(param_file_path, "w") as f:
        f.write(f"Total Parameters: {total_params}\n")
        f.write(f"Trainable Parameters: {trainable_params}\n")
    print(f"Saved parameter count to {param_file_path}")
    
    # Optimizer / loss / (optional) scheduler
    # -------------------------------------------------------------------
    # NEW: Implement Differential Learning Rates for Fine-Tuning
    # -------------------------------------------------------------------
    if "convnext" in args.model_name.lower() or "ast" in args.model_name.lower():
        # Group 1: New layers (Pitch MLP and Fusion Head) - Use the base LR (args.lr)
        # Assumes the model structure has 'head' and 'pitch' attributes.
        head_params = list(model.head.parameters()) + list(model.pitch.parameters())

        # Group 2: Pre-trained Backbone (ConvNeXt/ViT Encoder) - Use a much lower LR
        # Assumes the ConvNeXt/AST model is exposed as 'model.mel.convnext' or 'model.mel.vit'
        if hasattr(model.mel, 'convnext'):
            backbone_params = list(model.mel.convnext.parameters())
        elif hasattr(model.mel, 'vit'):
            backbone_params = list(model.mel.vit.parameters())
        else:
            # Fallback if the model structure is unexpected
            print("WARNING: Could not identify pre-trained backbone. Using default optimizer.")
            backbone_params = []
        
        optimizer_parameters = [
            # Group A: Pre-trained Backbone (e.g., 1/10th of args.lr)
            # If args.lr=1e-4, this group gets 1e-5
            {'params': backbone_params, 'lr': args.lr * 0.1}, 
            
            # Group B: Newly Added Head/MLP (Gets the command-line LR, e.g., 1e-4)
            {'params': head_params, 'lr': args.lr}
        ]
        
        # Only pass the groups with parameters to the optimizer
        opt = torch.optim.AdamW([p for p in optimizer_parameters if p['params']], 
                                weight_decay=args.weight_decay)
        print(f"Using Differential LR: Backbone={args.lr*0.1:.1e}, Head={args.lr:.1e}")
    else:
        # Default optimizer for baseline models
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # -------------------------------------------------------------------
    
    # SmoothL1 (Huber) works well for bounded [0,1] regression
    loss_fn = nn.SmoothL1Loss(beta=0.02) # slightly sensitive around 0

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda"))
    best_mae = float("inf")
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CHECKPOINTS_DIR / f"best_{args.model_name}.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        seen = 0
        for mel, pitch, y, _ in train_loader:
            mel, pitch, y = mel.to(device), pitch.to(device), y.to(device)

            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device.type == "cuda")):
                y_hat = model(mel, pitch)
                loss = loss_fn(y_hat, y)

            scaler.scale(loss).backward()
            # Gradient clipping helps with tiny batches / variable lengths
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(opt)
            scaler.update()

            running += loss.item() * mel.size(0)
            seen += mel.size(0)

        train_loss = running / max(1, seen)
        eval_metrics = evaluate(model, eval_loader, device, param_order)
        eval_mae = eval_metrics["mae"]

        print(f"[Epoch {epoch:02d}] train_loss={train_loss:.4f}  eval_mae={eval_mae:.4f}")

        # Save best
        if eval_mae < best_mae:
            best_mae = eval_mae
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "epoch": epoch,
                    "eval_mae": eval_mae,
                    "param_order": param_order,
                    "args": vars(args),
                },
                ckpt_path,
            )
            print(f"  ✓ Saved new best to {ckpt_path.name} (mae={eval_mae:.4f})")

    print("Training done.")
    print(f"Best eval MAE: {best_mae:.4f} | checkpoint: {ckpt_path}")
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--num_workers", type=int, default=2)
    # New argument for selecting the model
    p.add_argument("--model_name", type=str, default="baseline_small") 
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    train(args)
