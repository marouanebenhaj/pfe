# CLAUDE.md — synthInvV3

This file is the continuity document for synthInvV3. If context runs out mid-session,
a new conversation can read this file and resume from the correct step.

---

## Why V3 Exists

V2 (synthInvV2) achieved **0.0667 MAE** in 30 epochs vs V1's 0.075 at 100 epochs.
Two bottlenecks were identified from the training logs:

1. **Data sparsity** — 42,520 samples, each preset rendered at only ONE random MIDI note.
   The FiLM pitch conditioning module can't learn "same parameters at different pitches"
   because it never sees this in training. Pitch generalization is poor.

2. **Overfitting** — 4.7× train/eval gap (train=0.014, eval=0.066). SpecAugment
   (time + frequency masking on mel inputs) directly addresses this.

**V3 fixes both without changing the architecture.**

---

## What Changed vs V2

| Component | V2 | V3 |
|---|---|---|
| Dataset size | 42,520 (1 MIDI note/preset) | ~127,000 (3 MIDI notes/preset) |
| Rendering | step5: 1 random note per preset | step5b: 3 fixed notes per preset |
| Training augmentation | None | SpecAugment (time + freq masking) |
| Model architecture | ConvNeXt/AST/Baseline + FiLM + GroupedHead | Same — no changes |
| Loss, optimizer, LR | Weighted SmoothL1, AdamW, OneCycleLR | Same |

---

## Environment Setup

```bash
# Same venv as pfe and V2 — no separate venv needed
C:\Users\internal.research\Desktop\MarouaneBenHajHassineCapstone\SynthInv\pfe\venv\Scripts\python.exe

# Activate if running interactively
cd pfe
venv\Scripts\activate
```

---

## Build Checklist (Resume Here if Context Ran Out)

```
[x] 1. Create synthInvV3/CLAUDE.md                          ← this file
[x] 2. Create V3 folder skeleton
[x] 3. Copy unchanged files from V2
[x] 4. Write synthInvV3/data_pipeline/config/file_paths.py
[x] 5. Write synthInvV3/models/train.py  (+ SpecAugment)
[x] 6. Write synthInvV3/train_all_v3.bat
[x] 7. Write pfe/data_pipeline/src/pipeline/step5b_multi_midi_render.py

[ ] 8. Run step5b  (overnight — ~126k Vital renders)
        cd C:\...\SynthInv\pfe\data_pipeline
        ..\venv\Scripts\python.exe -m src.pipeline.step5b_multi_midi_render
        Expected: ~168,000 entries in combined_dataset.jsonl

[ ] 9. Run V3 data pipeline steps 6-10
        cd C:\...\SynthInv\synthInvV3\data_pipeline
        ..\..\..\pfe\venv\Scripts\python.exe scripts\run_pipeline.py
        Expected: splits/split_0..4 with ~127,000 samples total

[ ] 10. Train all models
        cd C:\...\SynthInv\synthInvV3
        train_all_v3.bat

[ ] 11. Test all models
        cd C:\...\SynthInv\synthInvV3
        python models\test.py --model_name convnext-tiny-v2 --mss_subset 0
        python models\test.py --model_name convnext-base-v2 --mss_subset 0
        python models\test.py --model_name ast-small-v2     --mss_subset 0
        python models\test.py --model_name ast-base-v2      --mss_subset 0
        python models\test.py --model_name baseline-v2      --mss_subset 0
```

---

## Commands Reference

### Data Pipeline

```bash
cd synthInvV3/data_pipeline

# Run all preprocessing steps (6-10)
python scripts/run_pipeline.py

# Run a single step
python scripts/run_single_step.py <step_number>
python scripts/run_single_step.py 10 --recompute_stats
python scripts/run_single_step.py 7 --overwrite
```

**Step descriptions:**
- Step 6: Silence filtering — copies/filters pfe's combined_dataset.jsonl
- Step 7: Multi-scale mel extraction — generates fine/mid/coarse .npy files
- Step 8: Convert param strings to floats ("2.5 secs" → 2.5)
- Step 9: Preset-level 80/10/10 split (all renders of same preset go to same partition — prevents leakage)
- Step 10: Z-score normalize mels, normalize 16 parameters

### New Audio Rendering (run BEFORE step 6)

```bash
cd C:\Users\internal.research\Desktop\MarouaneBenHajHassineCapstone\SynthInv\pfe\data_pipeline
..\venv\Scripts\python.exe -m src.pipeline.step5b_multi_midi_render
```

### Model Training

```bash
cd synthInvV3

# Train single model
python models/train.py --model_name convnext-tiny-v2 --epochs 40 --batch_size 384 \
    --lr 2e-3 --weight_decay 5e-3 --num_workers 8 --weighted_loss --specaugment

# Train all models (recommended)
train_all_v3.bat
```

### Testing

```bash
python models/test.py --model_name convnext-tiny-v2 --mss_subset 0
```

Results saved to `checkpoints/{model_name}/test_results.txt`

### Inference + Render

```bash
python models/inference.py audio.wav --model_name convnext-tiny-v2 --split 0 \
    --midi_note 60 --render --output out.wav
```

---

## Architecture (same as V2)

All V3 models share:
1. **Mel encoder** — pretrained ConvNeXt/ViT or custom CNN, accepts (B, 3, 128, 224)
2. **PitchMLP** — sinusoidal embedding → 2-layer MLP → 128-dim pitch vector
3. **FiLMConditioner** — pitch modulates mel embedding via learned (γ, β) affine
4. **GroupedPredictionHead** — 4 specialized MLPs (osc/env/filter/misc) → 16 outputs

**Input:** (B, 3, 128, 224) stacked fine/mid/coarse mel + (B, 1) normalized MIDI note
**Output:** (B, 16) predicted parameters in [0, 1]

**Loss:** Weighted SmoothL1 (β=0.02), oscillator group at 2× weight
**Optimizer:** AdamW with differential LR (backbone × 0.1, head at full LR)
**Scheduler:** OneCycleLR, pct_start=0.3

### SpecAugment (new in V3)

Applied in `MultiScaleMelDataset.__getitem__` during training only:
- 2 time masks, each up to 30 consecutive frames
- 2 frequency masks, each up to 15 consecutive mel bins
- Mask value = 0.0 (≈ mean of Z-scored input)
- Enabled with `--specaugment` flag; never applied to eval/test sets

---

## Available Model Presets

| Preset | Architecture | Epochs | Batch | LR | Notes |
|---|---|---|---|---|---|
| `convnext-tiny-v2` | ConvNeXt-tiny | 40 | 384 | 2e-3 | Primary model |
| `convnext-base-v2` | ConvNeXt-base | 40 | 256 | 1e-3 | Larger backbone |
| `ast-small-v2` | ViT-small | 40 | 256 | 1.5e-3 | |
| `ast-base-v2` | ViT-base | 40 | 128 | 8e-4 | |
| `baseline-v2` | Custom CNN | 50 | 512 | 3e-3 | Trains from scratch |

---

## Multi-MIDI Rendering Strategy (step5b)

Each existing preset is rendered at 3 fixed MIDI notes per timbre (not random):

| Timbre | MIDI Notes | Musical Range |
|---|---|---|
| bass | 24, 36, 48 | C1, C2, C3 |
| lead | 48, 60, 72 | C3, C4, C5 |
| pad | 36, 54, 72 | C2, C3#, C5 |
| percs | 36, 60, 78 | C2, C4, C6 |
| random | 24, 48, 72 | C1, C3, C5 |

The checkpoint system (hash = sorted_params + midi_note) automatically skips
any (preset, note) combination already rendered in V2.

---

## Directory Layout

```
synthInvV3/
    CLAUDE.md                   ← this file
    train_all_v3.bat
    requirements.txt
    models/
        models.py               ← copied from V2 (no changes)
        train.py                ← V2 + SpecAugment
        test.py                 ← copied from V2 (no changes)
        inference.py            ← copied from V2 (no changes)
    data_pipeline/
        config/
            file_paths.py       ← V3-specific paths
            parameters_config.py
            vital_config.py
        scripts/
            run_pipeline.py
            run_single_step.py
        src/                    ← copied from V2 (no changes)
        data/                   ← generated (not in git)
            dataset/
            spectrograms/
            splits/
    checkpoints/                ← generated (not in git)
        convnext-tiny-v2/
        convnext-base-v2/
        ast-small-v2/
        ast-base-v2/
        baseline-v2/

pfe/data_pipeline/src/pipeline/
    step5b_multi_midi_render.py ← new rendering script (shared with pfe)
```

---

## V2 Baseline Results (for comparison)

| Model | Mean Test MAE | Best Split MAE |
|---|---|---|
| convnext-tiny-v2 (30 ep) | 0.0667 ± 0.0007 | 0.0653 (split 4) |
| convnext-tiny-v2 (40 ep, wd=5e-3) | ~0.0665 | ~0.0657 |

**V3 target:** < 0.060 mean MAE across all splits.

Hardest parameters in V2 (most room for improvement):
- `oscillator_2_wave_frame`: 0.1491
- `oscillator_1_wave_frame`: 0.1208
- `oscillator_2_level`: 0.1073
- `oscillator_1_level`: 0.0969
- `oscillator_1_unison_voices`: 0.0987
