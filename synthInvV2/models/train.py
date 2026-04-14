"""
synthInvV2 training script.

Key differences vs synthInvV1/models/train.py:
  - MultiScaleMelDataset: loads 3 normalized mel scales (fine/mid/coarse)
  - ConvNeXt/AST: stacks to (3, 128, 224); baseline V2 CNN: tuple of (1,128,T)
  - Weighted SmoothL1 loss: OSC group gets 2x weight (hardest params)
  - FiLM + grouped heads handled transparently by models.py
  - 30 epochs default, OneCycleLR pct_start=0.3
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# ── Path setup ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent          # synthInvV2/
sys.path.insert(0, str(PROJECT_ROOT))                          # for models.models
sys.path.insert(0, str(PROJECT_ROOT / "data_pipeline"))        # for config.*

from models.models import build_model, get_param_order, count_parameters, PRESETS
from config.file_paths import SPLITS_DIR, CHECKPOINTS_DIR

# ── Reproducibility ────────────────────────────────────────────────────────────
def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


# ── Weighted loss weights (in PARAM_ORDER) ────────────────────────────────────
# OSC params (indices 0-6) carry 2x weight — they account for ~60% of MAE.
PARAM_WEIGHTS = torch.ones(16, dtype=torch.float32)
PARAM_WEIGHTS[0:7] = 2.0   # oscillator group


# ── Dataset ───────────────────────────────────────────────────────────────────
def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _resolve_path(stored: str, fallback_root: Path, subdir_anchor: str = "data_pipeline") -> Path:
    """Try absolute path first, then re-anchor relative to fallback_root."""
    p = Path(stored)
    if p.exists():
        return p
    parts = p.parts
    if subdir_anchor in parts:
        idx = parts.index(subdir_anchor)
        p = fallback_root / "data_pipeline" / Path(*parts[idx + 1:])
    if p.exists():
        return p
    raise FileNotFoundError(f"Cannot resolve path: {stored}")


class MultiScaleMelDataset(Dataset):
    """
    Loads 3-scale normalized mel specs + pitch + 16 target parameters.

    Row keys expected in JSONL:
      spec_fine_norm_path, spec_mid_norm_path, spec_coarse_norm_path
      pitch_norm, normalized_params (dict)
    """
    def __init__(
        self,
        jsonl_path: Path,
        param_order: List[str],
        multiscale: bool = True,
    ):
        self.rows = _read_jsonl(jsonl_path)
        self.param_order = param_order
        self.multiscale = multiscale
        self.root = PROJECT_ROOT / "data_pipeline"
        if not self.rows:
            raise RuntimeError(f"No rows in {jsonl_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]

        if self.multiscale:
            fine   = np.load(_resolve_path(r["spec_fine_norm_path"],   self.root)).astype(np.float32)
            mid    = np.load(_resolve_path(r["spec_mid_norm_path"],    self.root)).astype(np.float32)
            coarse = np.load(_resolve_path(r["spec_coarse_norm_path"], self.root)).astype(np.float32)
            # Return as stacked tensor (3, 128, T) — collate will handle padding/crop
            mel = (
                torch.from_numpy(fine).unsqueeze(0),    # (1, 128, T_fine)
                torch.from_numpy(mid).unsqueeze(0),     # (1, 128, T_mid)
                torch.from_numpy(coarse).unsqueeze(0),  # (1, 128, T_coarse)
            )
        else:
            mid  = np.load(_resolve_path(r["spec_mid_norm_path"], self.root)).astype(np.float32)
            mel  = torch.from_numpy(mid).unsqueeze(0)  # (1, 128, T)

        pitch  = torch.tensor([float(r["pitch_norm"])], dtype=torch.float32)
        params = r["normalized_params"]
        y      = torch.tensor([float(params[k]) for k in self.param_order], dtype=torch.float32)
        return mel, pitch, y


# ── Collate functions ─────────────────────────────────────────────────────────

def _pad_or_crop(t: torch.Tensor, target_T: int, pad_value: float = 0.0) -> torch.Tensor:
    """(C, H, T) → (C, H, target_T)"""
    T = t.shape[-1]
    if T < target_T:
        t = F.pad(t, (0, target_T - T), value=pad_value)
    elif T > target_T:
        t = t[..., :target_T]
    return t


def collate_pretrained_multiscale(batch, target_T: int = 224):
    """
    For ConvNeXt/AST with multiscale=True.
    Input mel is tuple (fine, mid, coarse) each (1, 128, T).
    Output: stacked (B, 3, 128, 224).
    """
    mels, pitches, ys = zip(*batch)
    stacked = []
    for fine, mid, coarse in mels:
        f = _pad_or_crop(fine,   target_T, pad_value=fine.min().item())
        m = _pad_or_crop(mid,    target_T, pad_value=mid.min().item())
        c = _pad_or_crop(coarse, target_T, pad_value=coarse.min().item())
        stacked.append(torch.cat([f, m, c], dim=0))  # (3, 128, 224)
    return torch.stack(stacked), torch.stack(pitches), torch.stack(ys), None


def collate_pretrained_single(batch, target_T: int = 224):
    """
    For ConvNeXt/AST with multiscale=False (mid only).
    Output: (B, 1, 128, 224).
    """
    mels, pitches, ys = zip(*batch)
    padded = [_pad_or_crop(m, target_T, pad_value=m.min().item()) for m in mels]
    return torch.stack(padded), torch.stack(pitches), torch.stack(ys), None


def collate_baseline_multiscale(batch):
    """
    For SynthParamNetV2 with multiscale=True.
    Returns fine/mid/coarse as separate padded tensors; model receives them as a tuple.
    """
    mels, pitches, ys = zip(*batch)
    fines, mids, coarses = zip(*mels)

    def pad_batch(tensors):
        max_T = max(t.shape[-1] for t in tensors)
        return torch.stack([_pad_or_crop(t, max_T) for t in tensors])

    return (
        (pad_batch(fines), pad_batch(mids), pad_batch(coarses)),
        torch.stack(pitches),
        torch.stack(ys),
        None,
    )


def collate_baseline_single(batch):
    """SynthParamNetV2 multiscale=False — pad to max T in batch."""
    mels, pitches, ys = zip(*batch)
    max_T = max(m.shape[-1] for m in mels)
    padded = [_pad_or_crop(m, max_T) for m in mels]
    return torch.stack(padded), torch.stack(pitches), torch.stack(ys), None


def get_collate_fn(model_name: str, multiscale: bool):
    is_pretrained = "convnext" in model_name or "ast" in model_name
    if is_pretrained:
        return collate_pretrained_multiscale if multiscale else collate_pretrained_single
    else:
        return collate_baseline_multiscale if multiscale else collate_baseline_single


# ── Evaluation ────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    param_order: List[str],
    model_name: str,
    multiscale: bool,
) -> Dict[str, float]:
    model.eval()
    mae_sum = 0.0
    n = 0
    per_param_sum = torch.zeros(len(param_order), device=device)

    for mel, pitch, y, _ in loader:
        pitch, y = pitch.to(device), y.to(device)

        if multiscale and "baseline" in model_name:
            mel = tuple(m.to(device) for m in mel)
        else:
            mel = mel.to(device)

        y_hat = model(mel, pitch)
        diff  = (y_hat - y).abs()
        mae_sum += diff.mean().item() * pitch.size(0)
        per_param_sum += diff.mean(dim=0) * pitch.size(0)
        n += pitch.size(0)

    out = {"mae": mae_sum / max(1, n)}
    per = (per_param_sum / max(1, n)).cpu().tolist()
    for name, v in zip(param_order, per):
        out[f"mae/{name}"] = v
    return out


# ── Training ──────────────────────────────────────────────────────────────────
def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    multiscale: bool = not args.no_multiscale

    model_save_dir = CHECKPOINTS_DIR / args.model_name
    model_save_dir.mkdir(parents=True, exist_ok=True)
    log_path = model_save_dir / "training_log.txt"

    def log(msg: str) -> None:
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
            f.flush()

    log_mode = "a" if args.start_split > 0 else "w"
    with open(log_path, log_mode, encoding="utf-8") as f:
        f.write(f"Training {args.model_name}\n{'='*40}\n")
        f.write(f"multiscale={multiscale}  weighted_loss={args.weighted_loss}\n")
        if args.start_split > 0:
            f.write(f"[Resumed from split {args.start_split}]\n")

    log(f"Device: {device} | Checkpoints: {model_save_dir}")
    param_order = get_param_order()
    collate_fn  = get_collate_fn(args.model_name, multiscale)

    # Loss weight tensor
    weights = PARAM_WEIGHTS.to(device) if args.weighted_loss else None

    for split_idx in range(args.start_split, 5):
        seed_everything(args.seed + split_idx)
        log(f"\n--- Split {split_idx} ---")

        split_dir  = SPLITS_DIR / f"split_{split_idx}"
        train_jsonl = split_dir / "train_norm.jsonl"
        eval_jsonl  = split_dir / "eval_norm.jsonl"

        if not train_jsonl.exists():
            log(f"  [skip] {train_jsonl} not found")
            continue

        train_ds = MultiScaleMelDataset(train_jsonl, param_order, multiscale=multiscale)
        eval_ds  = MultiScaleMelDataset(eval_jsonl,  param_order, multiscale=multiscale)

        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=True,
            collate_fn=collate_fn, persistent_workers=(args.num_workers > 0),
        )
        eval_loader = DataLoader(
            eval_ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
            collate_fn=collate_fn, persistent_workers=(args.num_workers > 0),
        )

        model = build_model(args.model_name, multiscale=multiscale).to(device)

        if split_idx == 0:
            total, trainable = count_parameters(model)
            log(f"Total params: {total:,}  Trainable: {trainable:,}")
            log(f"torch.compile: {args.compile}")

        # Differential LR: backbone at lr*0.1, head/FiLM/pitch at full lr
        # Must be set up BEFORE torch.compile so param groups resolve correctly
        is_pretrained = "convnext" in args.model_name or "ast" in args.model_name
        if is_pretrained:
            if hasattr(model.mel, "convnext"):
                backbone_params = list(model.mel.convnext.parameters())
            else:
                backbone_params = list(model.mel.vit.parameters())
            head_params = list(model.head.parameters())
            if hasattr(model, "pitch") and model.pitch is not None:
                head_params += list(model.pitch.parameters())
            if hasattr(model, "film") and model.film is not None:
                head_params += list(model.film.parameters())
            opt = torch.optim.AdamW([
                {"params": backbone_params, "lr": args.lr * 0.1},
                {"params": head_params,     "lr": args.lr},
            ], weight_decay=args.weight_decay)
        else:
            opt = torch.optim.AdamW(
                model.parameters(), lr=args.lr, weight_decay=args.weight_decay
            )

        # Compile after optimizer param groups are resolved
        if args.compile and device.type == "cuda":
            model = torch.compile(model)

        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=args.lr, epochs=args.epochs,
            steps_per_epoch=len(train_loader), pct_start=0.3,
        )
        loss_fn = nn.SmoothL1Loss(beta=0.02, reduction="none")
        scaler  = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        best_mae = float("inf")

        for epoch in range(1, args.epochs + 1):
            model.train()
            total_loss, seen = 0.0, 0

            for mel, pitch, y, _ in train_loader:
                pitch, y = pitch.to(device), y.to(device)
                if multiscale and "baseline" in args.model_name:
                    mel = tuple(m.to(device) for m in mel)
                else:
                    mel = mel.to(device)

                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    y_hat = model(mel, pitch)
                    per_param_loss = loss_fn(y_hat, y)        # (B, 16)
                    if weights is not None:
                        per_param_loss = per_param_loss * weights.unsqueeze(0)
                    loss = per_param_loss.mean()

                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                scheduler.step()

                total_loss += loss.item() * pitch.size(0)
                seen       += pitch.size(0)

            eval_res = evaluate(model, eval_loader, device, param_order, args.model_name, multiscale)
            vram_gb = torch.cuda.memory_reserved(0) / 1e9 if device.type == "cuda" else 0.0
            log(
                f"Split {split_idx} Ep {epoch:02d}/{args.epochs}: "
                f"Train={total_loss/seen:.4f}  Eval={eval_res['mae']:.4f}  "
                f"VRAM={vram_gb:.1f}GB"
            )

            if eval_res["mae"] < best_mae:
                best_mae = eval_res["mae"]
                ckpt_path = model_save_dir / f"best_{args.model_name}_split_{split_idx}.pt"
                torch.save({"model_state": model.state_dict(), "eval_mae": best_mae}, ckpt_path)
                log(f"  -> Saved best: {best_mae:.4f}")

    log("\nTraining complete.")


# ── CLI ────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train synthInvV2 models")
    p.add_argument("--model_name",     type=str,   default="convnext-tiny-v2",
                   help=f"One of: {list(PRESETS)}")
    p.add_argument("--epochs",         type=int,   default=30)
    p.add_argument("--batch_size",     type=int,   default=32)
    p.add_argument("--lr",             type=float, default=3e-4)
    p.add_argument("--weight_decay",   type=float, default=1e-4)
    p.add_argument("--num_workers",    type=int,   default=4)
    p.add_argument("--seed",           type=int,   default=42)
    p.add_argument("--weighted_loss",  action="store_true",
                   help="Apply 2x weight to oscillator params in loss")
    p.add_argument("--no_multiscale",  action="store_true",
                   help="Use mid-scale only (for ablation presets like *-mid)")
    p.add_argument("--compile", action="store_true",
                   help="Apply torch.compile() for faster training on RTX 4090+")
    p.add_argument("--start_split", type=int, default=0,
                   help="Resume training from this split index (0-4). Skips earlier splits.")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
