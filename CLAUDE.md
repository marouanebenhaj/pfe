# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

SynthInv is a synthesizer parameter inference system. Given an audio sample produced by the Vital VST3 synthesizer, neural networks predict the 16 synthesizer parameters that generated the sound. This is audio inverse engineering applied to music synthesis.

Three generations of the system are included:
- **synthInvV1/** — V1: single-scale mel, basic pitch MLP, 5-fold CV (~42k samples)
- **synthInvV2/** — V2: multi-scale mel (3 scales), FiLM pitch conditioning, grouped prediction head
- **synthInvV3/** — V3: same architecture as V2, 3× data (3 MIDI notes/preset), SpecAugment regularization

## Environment Setup

The shared venv lives in `synthInvV1/venv/` and is used by all three versions.

```bash
cd synthInvV1
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Requirements include PyTorch 2.5.1 with CUDA 12.1 (`--extra-index-url https://download.pytorch.org/whl/cu121`). A CUDA-capable GPU is expected for training.

## Common Commands

### V1 Data Pipeline

```bash
cd synthInvV1/data_pipeline

# Run preprocessing steps 6-10 (silence removal → mel specs → normalization → splits)
python scripts/run_pipeline.py

# Run a single pipeline step by number (1–10)
python scripts/run_single_step.py <step_number>
```

Steps 1–4 manage parameters/presets. Step 5 renders audio via the Vital VST3 plugin. Steps 6–10 preprocess audio into normalized mel spectrogram splits.

### V1 Model Training

```bash
cd synthInvV1

# Train with 5-fold cross-validation
python models/train.py --model_name ast-small --epochs 20 --batch_size 32

# Ablation: train without pitch conditioning
python models/train.py --model_name baseline-small --no_pitch
```

Available model names: `baseline-tiny`, `baseline-small`, `baseline-medium`, `ast-base`, `ast-small`, `convnext-tiny`, `convnext-base`.

### V1 Model Evaluation

```bash
python models/test.py --model_name ast-small
```

Reports per-split and mean±std MAE across the 16 parameters. Results saved to `checkpoints/{model_name}/test_results.txt`.

### V1 Inference

```bash
python models/inference.py <audio.wav>
```

## Architecture

### Data Flow

```
Vital presets (JSONL) → rendered WAV (44.1kHz, 4s) → mel spectrograms (128 bins, 2048 FFT, 512 hop) → normalized splits (JSONL, 5-fold CV)
```

Spectrograms are stored as `.npz` files; dataset splits reference them with metadata (path + 16 normalized parameters + MIDI pitch).

### Model Architectures (`synthInvV1/models/models.py`)

All models share a common structure: a mel-spectrogram encoder + `PitchMLP` (embeds normalized MIDI note via 2-layer MLP) + fusion head (3-layer MLP → sigmoid → 16 outputs).

- **SynthParamNet**: Custom CNN with Conv-BN-ReLU residual blocks and hybrid max+avg pooling.
- **ASTSynthParamNet**: Timm ViT (`vit_base/small_patch16_224`) adapted for 1-channel input, fixed 128×224 input.
- **ConvNeXtSynthParamNet**: Timm ConvNeXt (tiny/base) with modern residual + LayerNorm.

Loss: `SmoothL1Loss` (β=0.02). Optimizer: AdamW + OneCycleLR. Mixed precision (AMP) enabled.

### Key Config Files

- `synthInvV1/data_pipeline/config/parameters_config.py` — the 16 study parameters with min/max ranges and log10 scaling flags
- `synthInvV1/data_pipeline/config/vital_config.py` — VST3 plugin path, MIDI range (C0–C6), sample rate, render duration
- `synthInvV1/data_pipeline/config/file_paths.py` — dataset directory layout

### Checkpoint Layout

```
synthInvV1/checkpoints/{model_name}/
    fold_{n}/           # best model weights per split
    training_log.txt
    test_results.txt
```

### Vital Preset File

`synthInvV1/vital_moog_style.vstpreset` is the base Vital preset used for all audio rendering across V1, V2, and V3. Both `synthInvV2/data_pipeline/config/vital_config.py` and `synthInvV3/data_pipeline/config/vital_config.py` resolve it dynamically from the repo root.
