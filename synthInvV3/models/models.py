"""
synthInvV2 model architectures.

New components vs synthInvV1/models:
  - Multi-scale input: 3 mel scales stacked as 3-channel tensor (3, 128, 224)
  - FiLMConditioner: pitch modulates mel embedding via learned affine (γ, β)
  - GroupedPredictionHead: separate MLPs for oscillator / envelope / filter / misc groups
  - V2 model classes: ConvNeXtSynthParamNetV2, ASTSynthParamNetV2, SynthParamNetV2
  - Ablation flags: multiscale, use_film, use_grouped_head, use_pitch
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Any, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

# ── Parameter order (fixed, 16 targets) ────────────────────────────────────

PARAM_ORDER: List[str] = [
    "oscillator_1_wave_frame",    # 0   OSC group
    "oscillator_1_level",         # 1
    "oscillator_1_unison_voices", # 2
    "oscillator_1_unison_detune", # 3
    "oscillator_2_wave_frame",    # 4
    "oscillator_2_level",         # 5
    "oscillator_2_transpose",     # 6
    "envelope_1_attack",          # 7   ENV group
    "envelope_1_decay",           # 8
    "envelope_2_attack",          # 9
    "envelope_2_decay",           # 10
    "filter_1_cutoff",            # 11  FILTER group
    "filter_1_resonance",         # 12
    "sample_level",               # 13  MISC group
    "modulation_1_amount",        # 14
    "reverb_mix",                 # 15
]

# Group indices within PARAM_ORDER
OSC_IDX    = list(range(0, 7))   # 7 params
ENV_IDX    = list(range(7, 11))  # 4 params
FILTER_IDX = list(range(11, 13)) # 2 params
MISC_IDX   = list(range(13, 16)) # 3 params

def get_param_order() -> List[str]:
    return list(PARAM_ORDER)


# ── Shared building blocks (unchanged from synthInvV1) ──────────────────────

class ConvBNReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.act  = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ResidualBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.c1   = ConvBNReLU(ch, ch, 3, 1, 1)
        self.c2   = nn.Conv2d(ch, ch, 3, 1, 1, bias=False)
        self.bn2  = nn.BatchNorm2d(ch)
        self.act  = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.c1(x)
        return self.act(self.bn2(self.c2(out)) + x)


class MelEncoder(nn.Module):
    """Custom CNN encoder with hybrid max+avg time pooling."""
    def __init__(self, in_ch: int = 1, base: int = 32, n_stages: int = 3, blocks_per_stage: int = 2):
        super().__init__()
        layers: List[nn.Module] = [ConvBNReLU(in_ch, base, 3, 1, 1)]
        ch = base
        for _ in range(n_stages):
            for _ in range(blocks_per_stage):
                layers.append(ResidualBlock(ch))
            layers.append(ConvBNReLU(ch, ch * 2, 3, 2, 1))
            ch *= 2
        self.body   = nn.Sequential(*layers)
        self.out_ch = ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.body(x)
        x = x.mean(dim=2)          # avg over freq
        return torch.cat([x.amax(dim=-1), x.mean(dim=-1)], dim=-1)  # [B, out_ch*2]


class SinusoidalPitchEmbedding(nn.Module):
    def __init__(self, out_dim: int = 128):
        super().__init__()
        num_freqs = out_dim // 2
        self.register_buffer(
            "freqs",
            torch.logspace(0, 10, steps=num_freqs, base=2.0) * torch.pi
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        args = x @ self.freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class PitchMLP(nn.Module):
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.embed   = SinusoidalPitchEmbedding(out_dim=hidden)
        self.net     = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
        )
        self.out_dim = hidden

    def forward(self, p: torch.Tensor) -> torch.Tensor:
        return self.net(self.embed(p))


# ── NEW: FiLM pitch conditioning ────────────────────────────────────────────

class FiLMConditioner(nn.Module):
    """
    Feature-wise Linear Modulation.
    Takes pitch embedding → predicts (γ, β) → applies affine to mel embedding:
        output = (1 + γ) * mel_emb + β
    """
    def __init__(self, cond_dim: int, feature_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(cond_dim, feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, 2 * feature_dim),
        )
        # Initialize to identity (γ=0, β=0)
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, mel_emb: torch.Tensor, pitch_emb: torch.Tensor) -> torch.Tensor:
        params        = self.mlp(pitch_emb)
        gamma, beta   = params.chunk(2, dim=-1)
        return (1 + gamma) * mel_emb + beta


# ── NEW: Grouped prediction head ─────────────────────────────────────────────

def _mlp(in_dim: int, hidden: int, out_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(inplace=True), nn.Dropout(dropout),
        nn.Linear(hidden, hidden // 2), nn.ReLU(inplace=True),
        nn.Linear(hidden // 2, out_dim),
    )


class GroupedPredictionHead(nn.Module):
    """
    Four specialized MLPs — one per parameter group.
    Oscillator head is wider (harder parameters get more capacity).
    """
    def __init__(self, in_dim: int, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.osc_head    = _mlp(in_dim, hidden * 2, len(OSC_IDX),    dropout)
        self.env_head    = _mlp(in_dim, hidden // 2, len(ENV_IDX),   dropout)
        self.filter_head = _mlp(in_dim, hidden // 2, len(FILTER_IDX), dropout)
        self.misc_head   = _mlp(in_dim, hidden // 2, len(MISC_IDX),  dropout)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # Predict each group, then assemble in PARAM_ORDER
        osc    = self.osc_head(z)     # [B, 7]
        env    = self.env_head(z)     # [B, 4]
        filt   = self.filter_head(z)  # [B, 2]
        misc   = self.misc_head(z)    # [B, 3]
        return torch.sigmoid(torch.cat([osc, env, filt, misc], dim=-1))  # [B, 16]


class FlatPredictionHead(nn.Module):
    """Single MLP head — used in ablation (use_grouped_head=False)."""
    def __init__(self, in_dim: int, hidden: int = 256, n_params: int = 16, dropout: float = 0.1):
        super().__init__()
        self.net = _mlp(in_dim, hidden, n_params, dropout)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(z))


# ── Pretrained encoder adapters ──────────────────────────────────────────────

class MultiScaleConvNeXtEncoder(nn.Module):
    """
    ConvNeXt-tiny/base with first conv adapted for n_in_ch input channels.
    n_in_ch=3 → multi-scale (fine/mid/coarse stacked)
    n_in_ch=1 → single-scale (mid only, for ablation)
    """
    def __init__(self, pretrained_model_name: str, n_in_ch: int = 3):
        super().__init__()
        self.convnext = timm.create_model(pretrained_model_name, pretrained=True, num_classes=0)

        orig = self.convnext.stem[0]
        new_conv = nn.Conv2d(
            n_in_ch, orig.out_channels,
            kernel_size=orig.kernel_size, stride=orig.stride,
            padding=orig.padding,
            bias=orig.bias is not None,
        )
        # Initialize: average pretrained RGB weights across new channels
        with torch.no_grad():
            new_conv.weight.data = orig.weight.data.mean(dim=1, keepdim=True).repeat(1, n_in_ch, 1, 1) / n_in_ch
            if orig.bias is not None:
                new_conv.bias.data = orig.bias.data.clone()
        self.convnext.stem[0] = new_conv
        self.out_ch = self.convnext.head.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.convnext.forward_features(x)  # [B, out_ch, H, W]
        x_max = feats.amax(dim=(2, 3))
        x_avg = feats.mean(dim=(2, 3))
        return torch.cat([x_max, x_avg], dim=1)    # [B, out_ch * 2]


class MultiScaleASTEncoder(nn.Module):
    """
    ViT-small/base-patch16-224 with first conv adapted for n_in_ch channels.
    Returns CLS token embedding.
    """
    def __init__(self, pretrained_model_name: str, n_in_ch: int = 3):
        super().__init__()
        self.vit = timm.create_model(
            pretrained_model_name, pretrained=True, num_classes=0, dynamic_img_size=True
        )
        orig = self.vit.patch_embed.proj
        new_conv = nn.Conv2d(
            n_in_ch, orig.out_channels,
            kernel_size=orig.kernel_size, stride=orig.stride, padding=orig.padding,
        )
        with torch.no_grad():
            new_conv.weight.data = orig.weight.data.mean(dim=1, keepdim=True).repeat(1, n_in_ch, 1, 1) / n_in_ch
            new_conv.bias.data   = orig.bias.data.clone()
        self.vit.patch_embed.proj = new_conv
        self.out_ch = self.vit.embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.vit.forward_features(x)  # [B, tokens, embed_dim]
        return feats[:, 0, :]                 # CLS token [B, embed_dim]


# ── Multi-scale CNN (3 parallel branches) ───────────────────────────────────

class MultiScaleCNNEncoder(nn.Module):
    """
    Three independent MelEncoder branches — one per scale.
    Each takes (B, 1, 128, T) and outputs (B, out_ch*2).
    Final output: concatenation of all three → (B, out_ch*2*3).
    """
    def __init__(self, base: int = 32, n_stages: int = 3, blocks_per_stage: int = 2):
        super().__init__()
        self.fine_enc   = MelEncoder(1, base, n_stages, blocks_per_stage)
        self.mid_enc    = MelEncoder(1, base, n_stages, blocks_per_stage)
        self.coarse_enc = MelEncoder(1, base, n_stages, blocks_per_stage)
        self.out_ch     = self.fine_enc.out_ch  # before *2 and *3

    def forward(self, x_fine: torch.Tensor, x_mid: torch.Tensor, x_coarse: torch.Tensor) -> torch.Tensor:
        f = self.fine_enc(x_fine)
        m = self.mid_enc(x_mid)
        c = self.coarse_enc(x_coarse)
        return torch.cat([f, m, c], dim=-1)  # [B, out_ch*2*3]


# ── V2 main models ───────────────────────────────────────────────────────────

class ConvNeXtSynthParamNetV2(nn.Module):
    """
    Primary model: ConvNeXt + FiLM pitch conditioning + grouped heads.

    Input:
      mel:   (B, 3, 128, 224) if multiscale else (B, 1, 128, 224)
      pitch: (B, 1) normalized MIDI [0, 1]
    Output: (B, 16) predicted parameters in [0, 1]
    """
    def __init__(
        self,
        pretrained_model_name: str = "convnext_tiny_in22k",
        n_params: int = len(PARAM_ORDER),
        pitch_hidden: int = 128,
        fusion_hidden: int = 256,
        dropout: float = 0.1,
        use_pitch: bool = True,
        use_film: bool = True,
        use_grouped_head: bool = True,
        multiscale: bool = True,
    ):
        super().__init__()
        self.use_pitch       = use_pitch
        self.use_film        = use_film
        self.use_grouped_head = use_grouped_head

        n_in_ch = 3 if multiscale else 1
        self.mel = MultiScaleConvNeXtEncoder(pretrained_model_name, n_in_ch=n_in_ch)
        mel_dim  = self.mel.out_ch * 2   # max+avg pooling

        if use_pitch:
            self.pitch = PitchMLP(hidden=pitch_hidden)
            if use_film:
                self.film   = FiLMConditioner(cond_dim=pitch_hidden, feature_dim=mel_dim)
                head_in_dim = mel_dim
            else:
                self.film   = None
                head_in_dim = mel_dim + pitch_hidden
        else:
            self.pitch  = None
            self.film   = None
            head_in_dim = mel_dim

        if use_grouped_head:
            self.head = GroupedPredictionHead(head_in_dim, fusion_hidden, dropout)
        else:
            self.head = FlatPredictionHead(head_in_dim, fusion_hidden, n_params, dropout)

    def forward(self, mel: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
        z = self.mel(mel)

        if self.use_pitch and self.pitch is not None:
            pitch_emb = self.pitch(pitch)
            if self.use_film and self.film is not None:
                z = self.film(z, pitch_emb)
            else:
                z = torch.cat([z, pitch_emb], dim=-1)

        return self.head(z)


class ASTSynthParamNetV2(nn.Module):
    """ViT-small/base + FiLM + grouped heads."""
    def __init__(
        self,
        pretrained_model_name: str = "vit_small_patch16_224",
        n_params: int = len(PARAM_ORDER),
        pitch_hidden: int = 128,
        fusion_hidden: int = 256,
        dropout: float = 0.1,
        use_pitch: bool = True,
        use_film: bool = True,
        use_grouped_head: bool = True,
        multiscale: bool = True,
    ):
        super().__init__()
        self.use_pitch        = use_pitch
        self.use_film         = use_film
        self.use_grouped_head = use_grouped_head

        n_in_ch  = 3 if multiscale else 1
        self.mel = MultiScaleASTEncoder(pretrained_model_name, n_in_ch=n_in_ch)
        mel_dim  = self.mel.out_ch

        if use_pitch:
            self.pitch = PitchMLP(hidden=pitch_hidden)
            if use_film:
                self.film   = FiLMConditioner(cond_dim=pitch_hidden, feature_dim=mel_dim)
                head_in_dim = mel_dim
            else:
                self.film   = None
                head_in_dim = mel_dim + pitch_hidden
        else:
            self.pitch  = None
            self.film   = None
            head_in_dim = mel_dim

        if use_grouped_head:
            self.head = GroupedPredictionHead(head_in_dim, fusion_hidden, dropout)
        else:
            self.head = FlatPredictionHead(head_in_dim, fusion_hidden, n_params, dropout)

    def forward(self, mel: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
        z = self.mel(mel)
        if self.use_pitch and self.pitch is not None:
            pitch_emb = self.pitch(pitch)
            if self.use_film and self.film is not None:
                z = self.film(z, pitch_emb)
            else:
                z = torch.cat([z, pitch_emb], dim=-1)
        return self.head(z)


class SynthParamNetV2(nn.Module):
    """
    Custom CNN with 3 parallel MelEncoder branches (one per scale) + FiLM + grouped heads.
    mel input is a tuple (fine, mid, coarse) each (B, 1, 128, T) — variable T.
    """
    def __init__(
        self,
        n_params: int = len(PARAM_ORDER),
        mel_base: int = 32,
        mel_stages: int = 3,
        mel_blocks_per_stage: int = 2,
        pitch_hidden: int = 128,
        fusion_hidden: int = 256,
        dropout: float = 0.1,
        use_pitch: bool = True,
        use_film: bool = True,
        use_grouped_head: bool = True,
        multiscale: bool = True,
    ):
        super().__init__()
        self.use_pitch        = use_pitch
        self.use_film         = use_film
        self.use_grouped_head = use_grouped_head
        self.multiscale       = multiscale

        if multiscale:
            self.mel = MultiScaleCNNEncoder(mel_base, mel_stages, mel_blocks_per_stage)
            mel_dim  = self.mel.out_ch * 2 * 3   # 3 branches × max+avg
        else:
            self.mel = MelEncoder(1, mel_base, mel_stages, mel_blocks_per_stage)
            mel_dim  = self.mel.out_ch * 2

        if use_pitch:
            self.pitch = PitchMLP(hidden=pitch_hidden)
            if use_film:
                self.film   = FiLMConditioner(cond_dim=pitch_hidden, feature_dim=mel_dim)
                head_in_dim = mel_dim
            else:
                self.film   = None
                head_in_dim = mel_dim + pitch_hidden
        else:
            self.pitch  = None
            self.film   = None
            head_in_dim = mel_dim

        if use_grouped_head:
            self.head = GroupedPredictionHead(head_in_dim, fusion_hidden, dropout)
        else:
            self.head = FlatPredictionHead(head_in_dim, fusion_hidden, n_params, dropout)

    def forward(self, mel, pitch: torch.Tensor) -> torch.Tensor:
        if self.multiscale:
            # mel is a tuple of (fine, mid, coarse) each [B, 1, 128, T]
            z = self.mel(mel[0], mel[1], mel[2])
        else:
            z = self.mel(mel)

        if self.use_pitch and self.pitch is not None:
            pitch_emb = self.pitch(pitch)
            if self.use_film and self.film is not None:
                z = self.film(z, pitch_emb)
            else:
                z = torch.cat([z, pitch_emb], dim=-1)
        return self.head(z)


# ── Config dataclasses ────────────────────────────────────────────────────────

@dataclass
class ConvNeXtV2Config:
    pretrained_model_name: str = "convnext_tiny_in22k"
    pitch_hidden: int = 128
    fusion_hidden: int = 256
    dropout: float = 0.1
    n_params: int = len(PARAM_ORDER)
    use_pitch: bool = True
    use_film: bool = True
    use_grouped_head: bool = True
    multiscale: bool = True


@dataclass
class ASTV2Config:
    pretrained_model_name: str = "vit_small_patch16_224"
    pitch_hidden: int = 128
    fusion_hidden: int = 256
    dropout: float = 0.1
    n_params: int = len(PARAM_ORDER)
    use_pitch: bool = True
    use_film: bool = True
    use_grouped_head: bool = True
    multiscale: bool = True


@dataclass
class BaselineV2Config:
    mel_base: int = 32
    mel_stages: int = 3
    mel_blocks_per_stage: int = 2
    pitch_hidden: int = 128
    fusion_hidden: int = 256
    dropout: float = 0.1
    n_params: int = len(PARAM_ORDER)
    use_pitch: bool = True
    use_film: bool = True
    use_grouped_head: bool = True
    multiscale: bool = True


# ── Preset registry ───────────────────────────────────────────────────────────

PRESETS: Dict[str, Any] = {
    # ── Full system ──────────────────────────────────────────────────────────
    "convnext-tiny-v2":  ConvNeXtV2Config(pretrained_model_name="convnext_tiny_in22k"),
    "convnext-base-v2":  ConvNeXtV2Config(pretrained_model_name="convnext_base_in22k", fusion_hidden=512),
    "ast-small-v2":      ASTV2Config(pretrained_model_name="vit_small_patch16_224"),
    "ast-base-v2":       ASTV2Config(pretrained_model_name="vit_base_patch16_224"),
    "baseline-v2":       BaselineV2Config(),

    # ── Ablation: single scale (mid only) ────────────────────────────────────
    "convnext-tiny-v2-mid":    ConvNeXtV2Config(multiscale=False),
    "ast-small-v2-mid":        ASTV2Config(multiscale=False),
    "baseline-v2-mid":         BaselineV2Config(multiscale=False),

    # ── Ablation: no FiLM (concat instead) ───────────────────────────────────
    "convnext-tiny-v2-nofilm": ConvNeXtV2Config(use_film=False),

    # ── Ablation: flat head ───────────────────────────────────────────────────
    "convnext-tiny-v2-flathead": ConvNeXtV2Config(use_grouped_head=False),

    # ── Ablation: no pitch ────────────────────────────────────────────────────
    "convnext-tiny-v2-nopitch":  ConvNeXtV2Config(pretrained_model_name="convnext_tiny_in22k",  use_pitch=False),
    "convnext-base-v2-nopitch":  ConvNeXtV2Config(pretrained_model_name="convnext_base_in22k",  fusion_hidden=512, use_pitch=False),
    "ast-small-v2-nopitch":      ASTV2Config(pretrained_model_name="vit_small_patch16_224",     use_pitch=False),
    "ast-base-v2-nopitch":       ASTV2Config(pretrained_model_name="vit_base_patch16_224",      use_pitch=False),
    "baseline-v2-nopitch":       BaselineV2Config(use_pitch=False),

    # ── Ablation: uniform loss (training flag only, same architecture) ────────
    "convnext-tiny-v2-unweighted": ConvNeXtV2Config(),
}


def build_model(name: str, **overrides) -> nn.Module:
    if name not in PRESETS:
        raise KeyError(f"Unknown model preset '{name}'. Available: {list(PRESETS)}")
    cfg = PRESETS[name]
    kwargs = {**cfg.__dict__, **overrides}

    if isinstance(cfg, ConvNeXtV2Config):
        return ConvNeXtSynthParamNetV2(**kwargs)
    elif isinstance(cfg, ASTV2Config):
        return ASTSynthParamNetV2(**kwargs)
    elif isinstance(cfg, BaselineV2Config):
        return SynthParamNetV2(**kwargs)
    else:
        raise TypeError(f"Unknown config type: {type(cfg)}")


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
