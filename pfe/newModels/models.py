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
    """2x(Conv-BN) with a residual skip."""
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
    CNN encoder for Mel spectrograms with HYBRID POOLING (Max + Avg).
    """
    def __init__(self, in_ch: int = 1, base: int = 32, n_stages: int = 3, blocks_per_stage: int = 2):
        super().__init__()
        layers: List[nn.Module] = []
        layers.append(ConvBNReLU(in_ch, base, 3, 1, 1))
        ch = base
        for _ in range(n_stages):
            for _ in range(blocks_per_stage):
                layers.append(ResidualBlock(ch))
            layers.append(ConvBNReLU(ch, ch * 2, 3, 2, 1))
            ch *= 2
        self.body = nn.Sequential(*layers)
        self.out_ch = ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.body(x)
        x = x.mean(dim=2)
        x_max = x.amax(dim=-1)
        x_avg = x.mean(dim=-1)
        return torch.cat([x_max, x_avg], dim=-1)

# ----------------------------
# Pitch Embedding (The "Loud Speaker")
# ----------------------------
class SinusoidalPitchEmbedding(nn.Module):
    """
    Expands a scalar pitch input into a high-dimensional vector using Fourier features.
    FIXED: Uses logspace instead of power-of-2 to avoid float32 overflow/NaNs.
    """
    def __init__(self, out_dim: int = 128):
        super().__init__()
        self.out_dim = out_dim
        
        # We need out_dim / 2 frequencies (since we generate sin AND cos for each)
        num_freqs = out_dim // 2
        
        # Use logspace from 2^0 (1) to 2^10 (1024). 
        # This gives us a safe, high-resolution range without exploding to 2^63.
        self.register_buffer(
            "freqs", 
            torch.logspace(0, 10, steps=num_freqs, base=2.0) * torch.pi
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: [Batch, 1]
        # freqs shape: [out_dim/2]
        
        # Multiply x by frequencies -> [Batch, out_dim/2]
        args = x @ self.freqs.unsqueeze(0) 
        
        # Create sin and cos components -> [Batch, out_dim]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

class PitchMLP(nn.Module):
    """
    Upgraded MLP that uses Sinusoidal Embedding first.
    Default hidden size increased to 128 to match the complexity of the audio embedding.
    """
    def __init__(self, hidden: int = 128):
        super().__init__()
        # 1. Use the new Embedding layer first
        self.embed = SinusoidalPitchEmbedding(out_dim=hidden)
        
        # 2. Then standard MLP layers
        self.net = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
        )
        self.out_dim = hidden

    def forward(self, p: torch.Tensor) -> torch.Tensor:
        # p is [B, 1] (Normalized MIDI 0-1)
        x = self.embed(p) 
        return self.net(x)

# ----------------------------
# AST Encoder
# ----------------------------
class ASTMelEncoder(nn.Module):
    """
    Audio Spectrogram Transformer (AST).
    """
    def __init__(self, pretrained_model_name: str, patch_size: int = 16):
        super().__init__()
        
        # dynamic_img_size=True allows rectangular inputs (128x224)
        self.vit = timm.create_model(
            pretrained_model_name,
            pretrained=True,
            num_classes=0,
            dynamic_img_size=True 
        )
        
        original_conv = self.vit.patch_embed.proj
        new_conv = nn.Conv2d(
            in_channels=1,
            out_channels=original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding
        )
        new_conv.weight.data = original_conv.weight.data[:, 0:1, :, :]
        new_conv.bias.data = original_conv.bias.data
        self.vit.patch_embed.proj = new_conv
        self.out_ch = self.vit.embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.vit.forward_features(x)
        return x[:, 0, :]

# ----------------------------
# ConvNeXt Encoder
# ----------------------------
class ConvNeXtMelEncoder(nn.Module):
    """
    ConvNeXt encoder with 1-channel modification.
    """
    def __init__(self, pretrained_model_name: str):
        super().__init__()
        self.convnext = timm.create_model(pretrained_model_name, pretrained=True, num_classes=0)
        
        original_conv = self.convnext.stem[0]
        new_conv = nn.Conv2d(
            in_channels=1,
            out_channels=original_conv.out_channels,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=original_conv.bias is not None
        )
        new_conv.weight.data = original_conv.weight.data[:, 0:1, :, :]
        if original_conv.bias is not None:
            new_conv.bias.data = original_conv.bias.data
        self.convnext.stem[0] = new_conv
        self.out_ch = self.convnext.head.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.convnext.forward_features(x)

# ----------------------------
# Main Models
# ----------------------------
class SynthParamNet(nn.Module):
    """Baseline CNN model."""
    def __init__(self, n_params: int = 15, mel_base: int = 32, mel_stages: int = 3, 
                 mel_blocks_per_stage: int = 2, pitch_hidden: int = 128, 
                 fusion_hidden: int = 256, dropout: float = 0.1, use_pitch: bool = True):
        super().__init__()
        self.use_pitch = use_pitch
        self.mel = MelEncoder(in_ch=1, base=mel_base, n_stages=mel_stages, blocks_per_stage=mel_blocks_per_stage)
        
        if self.use_pitch:
            self.pitch = PitchMLP(hidden=pitch_hidden)
            fusion_in = (self.mel.out_ch * 2) + self.pitch.out_dim
        else:
            self.pitch = None
            fusion_in = (self.mel.out_ch * 2)
        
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
        
        if self.use_pitch and self.pitch is not None:
            pitch_emb = self.pitch(pitch)
            z = torch.cat([mel_emb, pitch_emb], dim=-1)
        else:
            z = mel_emb
            
        return torch.sigmoid(self.head(z))

class ASTSynthParamNet(nn.Module):
    """Transformer-based model."""
    def __init__(self, n_params: int = 15, pretrained_model_name: str = "vit_base_patch16_224", 
                 pitch_hidden: int = 128, fusion_hidden: int = 256, dropout: float = 0.1, use_pitch: bool = True):
        super().__init__()
        self.use_pitch = use_pitch
        self.mel = ASTMelEncoder(pretrained_model_name=pretrained_model_name)
        
        if self.use_pitch:
            self.pitch = PitchMLP(hidden=pitch_hidden)
            fusion_in = self.mel.out_ch + self.pitch.out_dim
        else:
            self.pitch = None
            fusion_in = self.mel.out_ch
        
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
        
        if self.use_pitch and self.pitch is not None:
            pitch_emb = self.pitch(pitch)
            z = torch.cat([mel_emb, pitch_emb], dim=-1)
        else:
            z = mel_emb
            
        return torch.sigmoid(self.head(z))

class ConvNeXtSynthParamNet(nn.Module):
    """ConvNeXt model with Hybrid Pooling."""
    def __init__(self, n_params: int = 15, pretrained_model_name: str = "convnext_tiny_in22k", 
                 pitch_hidden: int = 128, fusion_hidden: int = 256, dropout: float = 0.1, use_pitch: bool = True):
        super().__init__()
        self.use_pitch = use_pitch
        self.mel = ConvNeXtMelEncoder(pretrained_model_name=pretrained_model_name)
        
        if self.use_pitch:
            self.pitch = PitchMLP(hidden=pitch_hidden)
            fusion_in = (self.mel.out_ch * 2) + self.pitch.out_dim
        else:
            self.pitch = None
            fusion_in = (self.mel.out_ch * 2)
        
        self.head = nn.Sequential(
            nn.Linear(fusion_in, fusion_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fusion_hidden, fusion_hidden // 2),
            nn.ReLU(inplace=True),
            nn.Linear(fusion_hidden // 2, n_params),
        )

    def forward(self, mel: torch.Tensor, pitch: torch.Tensor) -> torch.Tensor:
        x = self.mel(mel)
        x_max = x.amax(dim=(2, 3)) 
        x_avg = x.mean(dim=(2, 3)) 
        mel_emb = torch.cat([x_max, x_avg], dim=1)
        
        if self.use_pitch and self.pitch is not None:
            pitch_emb = self.pitch(pitch)
            z = torch.cat([mel_emb, pitch_emb], dim=-1)
        else:
            z = mel_emb
            
        return torch.sigmoid(self.head(z))

# ----------------------------
# Config & Factory
# ----------------------------
@dataclass
class BaselineCNNConfig:
    mel_base: int = 32
    mel_stages: int = 3
    mel_blocks_per_stage: int = 2
    pitch_hidden: int = 128
    fusion_hidden: int = 256
    dropout: float = 0.1
    n_params: int = len(PARAM_ORDER)
    use_pitch: bool = True

@dataclass
class ASTConfig:
    pretrained_model_name: str = "vit_base_patch16_224"
    pitch_hidden: int = 128
    fusion_hidden: int = 256
    dropout: float = 0.1
    n_params: int = len(PARAM_ORDER)
    use_pitch: bool = True

@dataclass
class ConvNeXtConfig:
    pretrained_model_name: str = "convnext_tiny_in22k"
    pitch_hidden: int = 128
    fusion_hidden: int = 256
    dropout: float = 0.1
    n_params: int = len(PARAM_ORDER)
    use_pitch: bool = True

PRESETS: Dict[str, Any] = {
    # Baseline models
    "baseline-tiny": BaselineCNNConfig(mel_base=32, mel_stages=3, mel_blocks_per_stage=1, fusion_hidden=128, pitch_hidden=128),
    "baseline-small": BaselineCNNConfig(mel_base=32, mel_stages=3, mel_blocks_per_stage=2, fusion_hidden=256, pitch_hidden=128),
    "baseline-medium": BaselineCNNConfig(mel_base=32, mel_stages=4, mel_blocks_per_stage=2, fusion_hidden=384, dropout=0.2, pitch_hidden=128),
    
    # AST models
    "ast-base": ASTConfig(pretrained_model_name="vit_base_patch16_224", pitch_hidden=128),
    "ast-small": ASTConfig(pretrained_model_name="vit_small_patch16_224", pitch_hidden=128),
    
    # ConvNeXt models
    "convnext-tiny": ConvNeXtConfig(pretrained_model_name="convnext_tiny_in22k", pitch_hidden=128),
    "convnext-base": ConvNeXtConfig(pretrained_model_name="convnext_base_in22k", pitch_hidden=128)
}

def build_model(name: str = "baseline-tiny", **overrides) -> nn.Module:
    """
    Factory to build a model from a named preset with optional overrides.
    Example override: use_pitch=False
    """
    if name not in PRESETS:
        raise KeyError(f"Unknown model preset '{name}'.")
    cfg = PRESETS[name]
    
    # Merge the default config with any overrides passed (like use_pitch)
    model_kwargs = {**cfg.__dict__, **overrides}

    if isinstance(cfg, ASTConfig):
        return ASTSynthParamNet(
            n_params=model_kwargs['n_params'],
            pretrained_model_name=model_kwargs['pretrained_model_name'],
            pitch_hidden=model_kwargs['pitch_hidden'],
            fusion_hidden=model_kwargs['fusion_hidden'],
            dropout=model_kwargs['dropout'],
            use_pitch=model_kwargs['use_pitch']
        )
    elif isinstance(cfg, ConvNeXtConfig):
        return ConvNeXtSynthParamNet(
            n_params=model_kwargs['n_params'],
            pretrained_model_name=model_kwargs['pretrained_model_name'],
            pitch_hidden=model_kwargs['pitch_hidden'],
            fusion_hidden=model_kwargs['fusion_hidden'],
            dropout=model_kwargs['dropout'],
            use_pitch=model_kwargs['use_pitch']
        )
    elif isinstance(cfg, BaselineCNNConfig):
        return SynthParamNet(
            n_params=model_kwargs['n_params'],
            mel_base=model_kwargs['mel_base'],
            mel_stages=model_kwargs['mel_stages'],
            mel_blocks_per_stage=model_kwargs['mel_blocks_per_stage'],
            pitch_hidden=model_kwargs['pitch_hidden'],
            fusion_hidden=model_kwargs['fusion_hidden'],
            dropout=model_kwargs['dropout'],
            use_pitch=model_kwargs['use_pitch']
        )
    else:
        raise TypeError(f"Unknown config type: {type(cfg)}")

def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable