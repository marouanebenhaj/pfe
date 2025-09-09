# src/models/models.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------
# Targets (fixed order, size=15)
# ----------------------------
PARAM_ORDER: List[str] = [
    "envelope_1_attack",
    "envelope_1_decay",
    "filter_1_cutoff",
    "filter_1_resonance",
    "filter_2_cutoff",
    "filter_2_resonance",
    "lfo_1_frequency",
    "oscillator_1_level",
    "oscillator_1_unison_detune",
    "oscillator_1_unison_voices",
    "oscillator_1_wave_frame",
    "oscillator_2_level",
    "oscillator_2_wave_frame",
    "reverb_mix",
    "sample_level",
]


def get_param_order() -> List[str]:
    """Expose the canonical parameter order used for model outputs."""
    return list(PARAM_ORDER)


# ----------------------------
# Building blocks
# ----------------------------
class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ResidualBlock(nn.Module):
    """2×(Conv-BN) with a residual skip."""
    def __init__(self, ch: int):
        super().__init__()
        self.c1 = ConvBNReLU(ch, ch, 3, 1, 1)
        self.c2 = nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.c1(x)
        out = self.bn2(self.c2(out))
        return self.act(out + x)


class MelEncoder(nn.Module):
    """
    CNN encoder for Mel spectrograms.
    Input:  [B, 1, n_mels=128, T]
    Output: [B, C] (global pooled embedding)
    """
    def __init__(self, in_ch: int = 1, base: int = 32, n_stages: int = 3, blocks_per_stage: int = 2):
        super().__init__()
        assert n_stages >= 1, "n_stages must be >= 1"
        assert blocks_per_stage >= 1, "blocks_per_stage must be >= 1"

        layers: List[nn.Module] = []
        # stem
        layers.append(ConvBNReLU(in_ch, base, 3, 1, 1))

        ch = base
        for _ in range(n_stages):
            # residual blocks
            for _ in range(blocks_per_stage):
                layers.append(ResidualBlock(ch))
            # downsample (stride-2 conv)
            layers.append(ConvBNReLU(ch, ch * 2, 3, 2, 1))
            ch *= 2

        self.body = nn.Sequential(*layers)
        self.out_ch = ch  # channels after last stage

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1, 128, T]
        x = self.body(x)             # [B, C, F', T']
        x = x.mean(dim=-1)           # global mean over time -> [B, C, F']
        x = x.mean(dim=-1)           # global mean over freq -> [B, C]
        return x


class PitchMLP(nn.Module):
    """Tiny MLP for normalized pitch scalar in [0,1]."""
    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
        )
        self.out_dim = hidden

    def forward(self, p: torch.Tensor) -> torch.Tensor:
        # p: [B, 1]
        return self.net(p)


class SynthParamNet(nn.Module):
    """
    Baseline model: CNN mel encoder + pitch MLP -> fusion MLP -> 15 sigmoid outputs.
    Inputs:
      - mel:   [B, 1, 128, T]   (z-scored mels)
      - pitch: [B, 1]           (normalized to [0,1])
    Output:
      - y:     [B, 15]          (normalized parameters in [0,1])
    """
    def __init__(
        self,
        n_params: int = 15,
        mel_base: int = 32,
        mel_stages: int = 3,
        mel_blocks_per_stage: int = 2,
        pitch_hidden: int = 32,
        fusion_hidden: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.mel = MelEncoder(in_ch=1, base=mel_base, n_stages=mel_stages, blocks_per_stage=mel_blocks_per_stage)
        self.pitch = PitchMLP(hidden=pitch_hidden)

        fusion_in = self.mel.out_ch + self.pitch.out_dim
        self.head = nn.Sequential(
            nn.Linear(fusion_in, fusion_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, fusion_hidden // 2),
            nn.ReLU(inplace=True),
            nn.Linear(fusion_hidden // 2, n_params),
        )

    def forward(self, mel: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
        mel_emb = self.mel(mel)         # [B, C]
        pitch_emb = self.pitch(pitch)   # [B, H]
        z = torch.cat([mel_emb, pitch_emb], dim=-1)
        y = self.head(z)                # [B, 15]
        return torch.sigmoid(y)         # clamp to [0,1]


# ----------------------------
# Config + Factory
# ----------------------------
@dataclass
class BaselineCNNConfig:
    """Configuration for SynthParamNet."""
    # Mel encoder
    mel_base: int = 32
    mel_stages: int = 3
    mel_blocks_per_stage: int = 2
    # Pitch branch
    pitch_hidden: int = 32
    # Fusion head
    fusion_hidden: int = 256
    dropout: float = 0.1
    # Output
    n_params: int = len(PARAM_ORDER)


PRESETS: Dict[str, BaselineCNNConfig] = {
    # For quick local smoke tests (GTX 1650)
    "baseline-tiny": BaselineCNNConfig(
        mel_base=32,
        mel_stages=3,
        mel_blocks_per_stage=1,   # 1 block per stage
        pitch_hidden=32,
        fusion_hidden=128,
        dropout=0.1,
    ),
    # Main baseline for ~20k samples (RTX 4070)
    "baseline-small": BaselineCNNConfig(
        mel_base=32,
        mel_stages=3,
        mel_blocks_per_stage=2,   # 2 blocks per stage
        pitch_hidden=32,
        fusion_hidden=256,
        dropout=0.1,
    ),
    # If you empirically underfit
    "baseline-medium": BaselineCNNConfig(
        mel_base=32,
        mel_stages=4,
        mel_blocks_per_stage=2,
        pitch_hidden=32,
        fusion_hidden=384,
        dropout=0.2,
    ),
}


def build_model(name: str = "baseline-small", **overrides) -> SynthParamNet:
    """
    Factory to build a SynthParamNet from a named preset with optional overrides.
    Example:
        model = build_model("baseline-small", fusion_hidden=320, dropout=0.15)
    """
    if name not in PRESETS:
        raise KeyError(f"Unknown model preset '{name}'. Available: {list(PRESETS)}")
    cfg = PRESETS[name]
    # apply overrides
    cfg = BaselineCNNConfig(**{**cfg.__dict__, **overrides})
    model = SynthParamNet(
        n_params=cfg.n_params,
        mel_base=cfg.mel_base,
        mel_stages=cfg.mel_stages,
        mel_blocks_per_stage=cfg.mel_blocks_per_stage,
        pitch_hidden=cfg.pitch_hidden,
        fusion_hidden=cfg.fusion_hidden,
        dropout=cfg.dropout,
    )
    return model


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
