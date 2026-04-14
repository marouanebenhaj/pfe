# CLAUDE.md — synthInvV2

This file provides guidance to Claude Code when working with the `synthInvV2/` directory.

## Project Overview

`synthInvV2` is the second-generation synthesizer parameter inference system. Given an audio sample produced by the Vital VST3 synthesizer, neural networks predict the 16 synthesizer parameters that generated the sound.

**Key upgrades over `pfe/` (V1):**
- Multi-scale mel input: 3 spectrograms stacked as a 3-channel tensor (fine/mid/coarse)
- FiLM pitch conditioning: pitch modulates mel embedding via learned affine (γ, β)
- Grouped prediction head: 4 specialized MLPs — one per parameter group
- Weighted SmoothL1 loss: oscillator params get 2× weight
- Two-tier evaluation: MAE + Multi-Scale Spectral (MSS) loss via Vital re-render

The venv is shared with `synthInvV1/` — use `synthInvV1/venv/Scripts/python.exe` directly (see `train_all.bat`).

## Environment Setup

```bash
# Uses synthInvV1's venv — no separate venv needed
C:\Users\internal.research\Desktop\MarouaneBenHajHassineCapstone\SynthInv\synthInvV1\venv\Scripts\python.exe

# Or activate the venv and run from here
cd synthInvV1
venv\Scripts\activate
```

Requirements (PyTorch 2.5.1 + CUDA 12.1):
```bash
pip install -r synthInvV2/requirements.txt
```

## Common Commands

### Data Pipeline

```bash
cd synthInvV2/data_pipeline

# Run all preprocessing steps (reuses pfe audio — no re-render needed)
python scripts/run_pipeline.py

# Run a single step by number
python scripts/run_single_step.py <step_number>
```

The pipeline reuses rendered audio from `pfe/data_pipeline/data/audio/` and `combined_no_silence.jsonl`. It generates 3-scale mel spectrograms (fine/mid/coarse) and 5-fold CV splits under `data_pipeline/data/`.

### Model Training

```bash
cd synthInvV2

# Train with weighted loss + torch.compile (recommended for RTX 4090)
python models/train.py --model_name convnext-tiny-v2 --epochs 30 --batch_size 384 --lr 2e-3 --num_workers 8 --weighted_loss --compile

# Train AST model
python models/train.py --model_name ast-small-v2 --epochs 30 --batch_size 256 --lr 1.5e-3 --num_workers 8 --weighted_loss --compile

# Ablation: single scale only
python models/train.py --model_name convnext-tiny-v2-mid --no_multiscale

# Run both primary models sequentially
train_all.bat
```

Available model presets (defined in `models/models.py::PRESETS`):

| Preset | Architecture | Notes |
|---|---|---|
| `convnext-tiny-v2` | ConvNeXt-tiny | Primary model |
| `convnext-base-v2` | ConvNeXt-base | Larger |
| `ast-small-v2` | ViT-small | |
| `ast-base-v2` | ViT-base | |
| `baseline-v2` | Custom CNN | 3-branch multi-scale |
| `*-mid` variants | Any | Single-scale ablation |
| `convnext-tiny-v2-nofilm` | ConvNeXt-tiny | Concat pitch instead of FiLM |
| `convnext-tiny-v2-flathead` | ConvNeXt-tiny | Single MLP head |
| `convnext-tiny-v2-nopitch` | ConvNeXt-tiny | No pitch input |
| `convnext-tiny-v2-unweighted` | ConvNeXt-tiny | Uniform loss weights |

### Model Evaluation

```bash
# Tier 1 (MAE) + Tier 2 (MSS via Vital render, N=100)
python models/test.py --model_name convnext-tiny-v2

# MAE only (skip Vital rendering)
python models/test.py --model_name convnext-tiny-v2 --mss_subset 0
```

Results saved to `checkpoints/{model_name}/test_results.txt`.

### Inference

```bash
python models/inference.py <audio.wav> --model_name convnext-tiny-v2 --split 0 --midi_note 60
```

Defaults to MIDI 60 (middle C) if `--midi_note` is not provided.

## Architecture

### Data Flow

```
pfe audio (44.1kHz WAV, 4s)
  → 3 mel scales (fine/mid/coarse)
  → per-scale normalization (mean/std per split)
  → JSONL splits (spec_fine/mid/coarse_norm_path + pitch_norm + normalized_params)
  → model → 16 predicted parameters [0, 1] → denormalized Vital values
```

### Multi-Scale Mel Specs

All scales use 128 mel bins, fmin=20Hz, fmax=12kHz, power=2.0 (power spectrogram → dB):

| Scale | n_fft | hop_length | Captures |
|---|---|---|---|
| fine | 512 | 128 | Fast transients, attacks |
| mid | 2048 | 512 | Timbral balance (same as V1 baseline) |
| coarse | 8192 | 2048 | Harmonic/pitch structure |

### Model Structure (`models/models.py`)

All V2 models share:
1. **Mel encoder** — pretrained ConvNeXt/ViT or custom CNN — accepts 3-ch or 1-ch input
2. **PitchMLP** — sinusoidal embedding → 2-layer MLP → 128-dim pitch vector
3. **FiLMConditioner** (optional) — predicts (γ, β) from pitch, applies affine to mel embedding
4. **GroupedPredictionHead** (or FlatPredictionHead for ablation) — sigmoid → 16 outputs

**Input shapes:**
- ConvNeXt/AST, multiscale=True: `(B, 3, 128, 224)` stacked tensor
- ConvNeXt/AST, multiscale=False: `(B, 1, 128, 224)` mid scale only
- Baseline V2 CNN, multiscale=True: tuple of `(B, 1, 128, T)` × 3 (variable length)

**Parameter groups and loss weights:**

| Group | Indices | # Params | Loss weight |
|---|---|---|---|
| Oscillator | 0–6 | 7 | 2× |
| Envelope | 7–10 | 4 | 1× |
| Filter | 11–12 | 2 | 1× |
| Misc | 13–15 | 3 | 1× |

### Training Details

- Loss: `SmoothL1Loss(beta=0.02)`, optionally weighted per group
- Optimizer: AdamW — differential LR: backbone at `lr × 0.1`, head/FiLM/pitch at full `lr`
- Scheduler: OneCycleLR, `pct_start=0.3`, 30 epochs
- Mixed precision (AMP) + optional `torch.compile`
- 5-fold cross-validation; best checkpoint saved per split

### Key Config Files

- `data_pipeline/config/parameters_config.py` — 16 parameters with min/max ranges, log10 scaling flags, MULTISCALE_CONFIG, MEL_CONFIG
- `data_pipeline/config/vital_config.py` — VST3 plugin path, MIDI info (44.1kHz, 4s, velocity=100)
- `data_pipeline/config/file_paths.py` — dataset directory layout; reuses `pfe/` audio

### Checkpoint Layout

```
checkpoints/{model_name}/
    best_{model_name}_split_{0..4}.pt   # best weights per fold
    training_log.txt
    test_results.txt
```

### Directory Layout

```
synthInvV2/
    models/
        models.py       # all V2 architectures + PRESETS registry
        train.py        # MultiScaleMelDataset, training loop, collate fns
        test.py         # MAE evaluation + MSS Vital re-render evaluation
        inference.py    # single-file prediction CLI
    data_pipeline/
        config/
            parameters_config.py
            vital_config.py
            file_paths.py
        data/
            spectrograms/   # .npz mel files (fine/mid/coarse)
            splits/         # 5 × split_{n}/train_norm.jsonl, eval_norm.jsonl, test_norm.jsonl
        scripts/
            run_pipeline.py
            run_single_step.py
    checkpoints/
    requirements.txt
    train_all.bat       # trains convnext-tiny-v2 + ast-small-v2 sequentially
```

## Notes

- The Vital VST3 plugin must be installed at `C:\Program Files\Common Files\VST3\Vital.vst3` for MSS evaluation and inference denormalization to work end-to-end.
- Envelope and filter parameters use **log10 normalization** — pay attention when debugging raw predicted values.
- `PARAM_ORDER` in `models.py` is the canonical parameter ordering for all model outputs. It differs from `STUDY_PARAMETERS` order in `parameters_config.py` — always use `get_param_order()` at runtime.
