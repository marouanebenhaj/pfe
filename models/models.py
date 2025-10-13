from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

# ----------------------------
# Targets (fixed order, size=15)
# ----------------------------
PARAM_ORDER: List[str] = [
   "oscillator_1_wave_frame",
    "oscillator_1_level",
    "oscillator_1_unison_voices",
    "oscillator_1_unison_detune",
    "oscillator_2_wave_frame",
    "oscillator_2_level",
    "oscillator_2_transpose",
    "sample_level",
    "envelope_1_attack",
    "envelope_1_decay",
    "filter_1_cutoff",
    "filter_1_resonance",
    "modulation_1_amount",
    "envelope_2_attack",
    "envelope_2_decay",
    "reverb_mix",
]


def get_param_order() -> List[str]:
    """Expose the canonical parameter order used for model outputs."""
    return list(PARAM_ORDER)


# ----------------------------
# Building blocks (retained from original)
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
        x = self.body(x)                # [B, C, F', T']
        x = x.mean(dim=-1)              # global mean over time -> [B, C, F']
        x = x.mean(dim=-1)              # global mean over freq -> [B, C]
        return x


class SynthParamNet(nn.Module):
    """
    Baseline model: CNN mel encoder + pitch MLP -> fusion MLP -> 15 sigmoid outputs.
    Inputs:
        - mel:   [B, 1, 128, T]  (z-scored mels)
        - pitch: [B, 1]          (normalized to [0,1])
    Output:
        - y:     [B, 15]         (normalized parameters in [0,1])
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
        mel_emb = self.mel(mel)
        pitch_emb = self.pitch(pitch)
        z = torch.cat([mel_emb, pitch_emb], dim=-1)
        y = self.head(z)
        return torch.sigmoid(y)


# ----------------------------
# Pitch branch (reused)
# ----------------------------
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
        return self.net(p)


# ----------------------------
# New AST-based Mel Encoder
# ----------------------------
class ASTMelEncoder(nn.Module):
    """
    Audio Spectrogram Transformer (AST) encoder for Mel spectrograms.
    Loads a pretrained ViT from timm and adapts its patch embedding for 1 channel input.
    """
    def __init__(self, pretrained_model_name: str, patch_size: int = 16):
        super().__init__()
        
        # Load a pretrained ViT model from timm
        self.vit = timm.create_model(
            pretrained_model_name,
            pretrained=True,
            num_classes=0  # Set num_classes to 0 to remove the classification head
        )
        
        # Modify the patch embedding layer to accept a single input channel
        original_conv = self.vit.patch_embed.proj
        
        new_conv = nn.Conv2d(
            in_channels=1,
            out_channels=original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding
        )
        
        # Copy the weights from the original first channel to the new single channel
        new_conv.weight.data = original_conv.weight.data[:, 0:1, :, :]
        new_conv.bias.data = original_conv.bias.data
        
        # Replace the original patch embedding with the new one
        self.vit.patch_embed.proj = new_conv

        # Define the output dimension
        self.out_ch = self.vit.embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.vit.forward_features(x)
        cls_token_output = x[:, 0, :]
        return cls_token_output

# ----------------------------
# New ConvNeXt-based Mel Encoder
# ----------------------------
class ConvNeXtMelEncoder(nn.Module):
    """
    ConvNeXt encoder for Mel spectrograms.
    Loads a pretrained ConvNeXt from timm and adapts its stem for 1 channel input.
    """
    def __init__(self, pretrained_model_name: str):
        super().__init__()

        # Load a pretrained ConvNeXt model from timm
        self.convnext = timm.create_model(
            pretrained_model_name,
            pretrained=True,
            num_classes=0  # Set num_classes to 0 to remove the classification head
        )

        # Modify the stem (first conv layer) to accept a single input channel
        original_conv = self.convnext.stem[0]

        new_conv = nn.Conv2d(
            in_channels=1,
            out_channels=original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=original_conv.bias is not None
        )

        # Copy the weights from the original first channel to the new single channel
        new_conv.weight.data = original_conv.weight.data[:, 0:1, :, :]
        if original_conv.bias is not None:
            new_conv.bias.data = original_conv.bias.data
        
        # Replace the original stem with the new one
        self.convnext.stem[0] = new_conv

        # Define the output dimension
        self.out_ch = self.convnext.head.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The forward_features method in ConvNeXt takes care of all blocks and pooling
        x = self.convnext.forward_features(x)
        return x

# ----------------------------
# New Main Models
# ----------------------------
class ASTSynthParamNet(nn.Module):
    """
    AST model: AST mel encoder + pitch MLP -> fusion MLP -> 15 sigmoid outputs.
    """
    def __init__(
        self,
        n_params: int = 15,
        pretrained_model_name: str = "vit_base_patch16_224",
        pitch_hidden: int = 32,
        fusion_hidden: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.mel = ASTMelEncoder(pretrained_model_name=pretrained_model_name)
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
        mel_emb = self.mel(mel)
        pitch_emb = self.pitch(pitch)
        z = torch.cat([mel_emb, pitch_emb], dim=-1)
        y = self.head(z)
        return torch.sigmoid(y)

class ConvNeXtSynthParamNet(nn.Module):
    """
    ConvNeXt model: ConvNeXt mel encoder + pitch MLP -> fusion MLP -> 15 sigmoid outputs.
    """
    def __init__(
        self,
        n_params: int = 15,
        pretrained_model_name: str = "convnext_tiny_in22k",
        pitch_hidden: int = 32,
        fusion_hidden: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.mel = ConvNeXtMelEncoder(pretrained_model_name=pretrained_model_name)
        self.pitch = PitchMLP(hidden=pitch_hidden)
        self.global_pool = nn.AdaptiveAvgPool2d(1)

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
        mel_emb = self.mel(mel)
        # Apply global average pooling to convert from 4D to 2D tensor
        mel_emb = self.global_pool(mel_emb).flatten(1)
        pitch_emb = self.pitch(pitch)
        z = torch.cat([mel_emb, pitch_emb], dim=-1)
        y = self.head(z)
        return torch.sigmoid(y)


# ----------------------------
# Config + Factory
# ----------------------------
@dataclass
class BaselineCNNConfig:
    """Configuration for SynthParamNet."""
    mel_base: int = 32
    mel_stages: int = 3
    mel_blocks_per_stage: int = 2
    pitch_hidden: int = 32
    fusion_hidden: int = 256
    dropout: float = 0.1
    n_params: int = len(PARAM_ORDER)


@dataclass
class ASTConfig:
    """Configuration for ASTSynthParamNet."""
    pretrained_model_name: str = "vit_base_patch16_224"
    pitch_hidden: int = 32
    fusion_hidden: int = 256
    dropout: float = 0.1
    n_params: int = len(PARAM_ORDER)

@dataclass
class ConvNeXtConfig:
    """Configuration for ConvNeXtSynthParamNet."""
    pretrained_model_name: str = "convnext_tiny_in22k"
    pitch_hidden: int = 32
    fusion_hidden: int = 256
    dropout: float = 0.1
    n_params: int = len(PARAM_ORDER)


PRESETS: Dict[str, Any] = {
    # For quick local smoke tests (GTX 1650)
    "baseline-tiny": BaselineCNNConfig(
        mel_base=32,
        mel_stages=3,
        mel_blocks_per_stage=1,
        pitch_hidden=32,
        fusion_hidden=128,
        dropout=0.1,
    ),
    # Main baseline for ~20k samples (RTX 4070)
    "baseline-small": BaselineCNNConfig(
        mel_base=32,
        mel_stages=3,
        mel_blocks_per_stage=2,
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
    # AST model with ~85M parameters
    "ast-base": ASTConfig(
        pretrained_model_name="vit_base_patch16_224",
        pitch_hidden=32,
        fusion_hidden=256,
        dropout=0.1,
    ),
    # New AST model with ~22M parameters
    "ast-small": ASTConfig(
        pretrained_model_name="vit_small_patch16_224",
        pitch_hidden=32,
        fusion_hidden=256,
        dropout=0.1,
    ),
    # ConvNeXt model (~28.5M parameters)
    "convnext-tiny": ConvNeXtConfig(
        pretrained_model_name="convnext_tiny_in22k",
        pitch_hidden=32,
        fusion_hidden=256,
        dropout=0.2,
    ),
    # A larger ConvNeXt model (~50M parameters)
    "convnext-base": ConvNeXtConfig(
        pretrained_model_name="convnext_base_in22k",
        pitch_hidden=32,
        fusion_hidden=256,
        dropout=0.1,
    )
}


def build_model(name: str = "baseline-tiny", **overrides) -> nn.Module:
    """
    Factory to build a model from a named preset with optional overrides.
    """
    if name not in PRESETS:
        raise KeyError(f"Unknown model preset '{name}'. Available: {list(PRESETS.keys())}")

    cfg = PRESETS[name]

    if isinstance(cfg, ASTConfig):
        cfg = ASTConfig(**{**cfg.__dict__, **overrides})
        model = ASTSynthParamNet(
            n_params=cfg.n_params,
            pretrained_model_name=cfg.pretrained_model_name,
            pitch_hidden=cfg.pitch_hidden,
            fusion_hidden=cfg.fusion_hidden,
            dropout=cfg.dropout,
        )
    elif isinstance(cfg, ConvNeXtConfig):
        cfg = ConvNeXtConfig(**{**cfg.__dict__, **overrides})
        model = ConvNeXtSynthParamNet(
            n_params=cfg.n_params,
            pretrained_model_name=cfg.pretrained_model_name,
            pitch_hidden=cfg.pitch_hidden,
            fusion_hidden=cfg.fusion_hidden,
            dropout=cfg.dropout,
        )
    elif isinstance(cfg, BaselineCNNConfig):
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
    else:
        raise TypeError(f"Unknown config type for preset '{name}': {type(cfg)}")

    return model


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable