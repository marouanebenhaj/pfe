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
| Dataset size | 42,520 (1 MIDI note/preset) | ~167,000 (3 MIDI notes/preset) |
| Rendering | step5: 1 random note per preset | step5b: 3 fixed notes per preset |
| Training augmentation | None | SpecAugment (time + freq masking) |
| Model architecture | ConvNeXt/AST/Baseline + FiLM + GroupedHead | Same — no changes |
| Loss, optimizer, LR | Weighted SmoothL1, AdamW, OneCycleLR | Same |
| test.py | V2-only, 5-fold, original WAV needed | Universal V2+V3, Vital re-render for MSS |

---

## Environment Setup

```bash
# Same venv as synthInvV1 and V2 — no separate venv needed
C:\Users\internal.research\Desktop\MarouaneBenHajHassineCapstone\SynthInv\synthInvV1\venv\Scripts\python.exe

# Activate if running interactively
cd synthInvV1
venv\Scripts\activate
```

---

## Build Checklist (Resume Here if Context Ran Out)

```
[x] 1.  Create synthInvV3/CLAUDE.md
[x] 2.  Create V3 folder skeleton
[x] 3.  Copy unchanged files from V2
[x] 4.  Write synthInvV3/data_pipeline/config/file_paths.py
[x] 5.  Write synthInvV3/models/train.py  (+ SpecAugment)
[x] 6.  Write synthInvV3/train_all_v3.bat
[x] 7.  Write synthInvV1/data_pipeline/src/pipeline/step5b_multi_midi_render.py
[x] 8.  Run step5b  — DONE: 167,572 entries in synthInvV1 combined_dataset.jsonl
[x] 9.  Run V3 data pipeline steps 6-10 — DONE
          - Step 6: ~167,572 rows kept (silence filter passes all — no truly silent clips)
          - Step 7: multi-scale mels extracted in ~23 min (GPU torchaudio, harmonic vectors REMOVED)
          - Step 8: param string → float conversion complete
          - Step 9: preset-level split — 1 split only (split_0): 133,994 train / 16,803 eval / 16,775 test
          - Step 10: Z-score normalization complete
[x] 10. Rewrite synthInvV3/models/test.py as universal evaluation script (V2+V3)
[~] 11. Train all 6 models via train_all_v3.bat — IN PROGRESS as of 2026-04-13
          convnext-tiny-v2      : training (ep 8/40 when last checked, eval MAE=0.0689)
          convnext-tiny-v2-nopitch : pending
          ast-small-v2          : pending
          ast-small-v2-nopitch  : pending
          baseline-v2           : pending
          baseline-v2-nopitch   : pending

[ ] 12. Evaluate all 6 models after training (see commands below)
[ ] 13. Compare V3 vs V2 results; determine whether pitch FiLM helps
```

---

## IMPORTANT: Training State

Training was launched via `train_all_v3.bat` (running as a background process).
**Check if training finished** before doing anything with models:

```bash
# Check which models have checkpoints
ls synthInvV3/checkpoints/

# Check latest epoch for a model
tail -5 synthInvV3/checkpoints/convnext-tiny-v2/training_log.txt
```

If training is still running, do not interrupt — just wait or do other work.

---

## Commands Reference

### Data Pipeline (all steps already complete — do not re-run unless rebuilding)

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
- Step 6: Silence filtering — filters synthInvV1's combined_dataset.jsonl. Uses `audio_dir` to resolve
          paths by filename only (fixes old-machine path prefix in first 44k rows).
- Step 7: Multi-scale mel extraction — generates fine/mid/coarse .npy files.
          Harmonic vectors NOT generated (not used in training, removed for speed).
- Step 8: Convert param strings to floats ("2.5 secs" → 2.5)
- Step 9: Preset-level 80/10/10 split — **ONE split only** (split_0), not 5-fold.
          All renders of same preset go to same partition (prevents leakage).
- Step 10: Z-score normalize mels, normalize 16 parameters

### Model Training

```bash
cd C:\Users\internal.research\Desktop\MarouaneBenHajHassineCapstone\SynthInv\synthInvV3

# Train all 6 models sequentially (use this — handles module paths correctly)
cmd //c train_all_v3.bat

# Train a single model manually (run from project root with -m flag)
python -m models.train --model_name convnext-tiny-v2 --epochs 40 --batch_size 384 \
    --lr 2e-3 --weight_decay 5e-3 --num_workers 8 --weighted_loss --specaugment
```

### Testing / Evaluation (run after training completes)

```bash
cd C:\Users\internal.research\Desktop\MarouaneBenHajHassineCapstone\SynthInv\synthInvV3

# MAE only (fast — no Vital render needed)
python -m models.test --model_name convnext-tiny-v2          --mss_subset 0
python -m models.test --model_name convnext-tiny-v2-nopitch  --mss_subset 0
python -m models.test --model_name ast-small-v2              --mss_subset 0
python -m models.test --model_name ast-small-v2-nopitch      --mss_subset 0
python -m models.test --model_name baseline-v2               --mss_subset 0
python -m models.test --model_name baseline-v2-nopitch       --mss_subset 0

# With MSS (requires Vital VST3 plugin — slower, 100 Vital renders per model)
python -m models.test --model_name convnext-tiny-v2 --mss_subset 100
```

Results saved to `checkpoints/{model_name}/test_results.txt`.

**For V2 model evaluation:**
```bash
python -m models.test --model_name convnext-tiny-v2 --version v2 --mss_subset 0
```

### Inference

```bash
python -m models.inference audio.wav --model_name convnext-tiny-v2 --midi_note 60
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

## Models Being Trained (V3)

| Preset | Architecture | Epochs | Batch | LR | WD | Notes |
|---|---|---|---|---|---|---|
| `convnext-tiny-v2` | ConvNeXt-tiny | 40 | 384 | 2e-3 | 5e-3 | With FiLM pitch |
| `convnext-tiny-v2-nopitch` | ConvNeXt-tiny | 40 | 384 | 2e-3 | 5e-3 | No pitch input |
| `ast-small-v2` | ViT-small | 40 | 256 | 1.5e-3 | 5e-3 | With FiLM pitch |
| `ast-small-v2-nopitch` | ViT-small | 40 | 256 | 1.5e-3 | 5e-3 | No pitch input |
| `baseline-v2` | Custom CNN | 50 | 512 | 3e-3 | 1e-3 | With FiLM pitch |
| `baseline-v2-nopitch` | Custom CNN | 50 | 512 | 3e-3 | 1e-3 | No pitch input |

All use `--weighted_loss --specaugment`. Checkpoint: `checkpoints/{model_name}/best_{model_name}.pt`.

---

## test.py — Universal Evaluation Script

`synthInvV3/models/test.py` supports both V2 and V3 models.

**Key design:**
- `--version v3` (default): uses V3 splits (1 split), loads `best_{name}.pt`
- `--version v2`: uses V2 splits (5 folds), loads `best_{name}_split_{n}.pt`
- MSS evaluation renders ground-truth params via Vital (reference) and predicted params via Vital,
  then computes multi-scale spectral loss between the two. **No original WAV files needed.**
  (V3 WAV files were deleted after mel extraction to free disk space.)
- `--mss_subset 0` skips MSS entirely (fast MAE-only evaluation)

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

## Data Paths

```
synthInvV1 audio (44.1kHz WAV, DO NOT DELETE — shared by V2 and V3 pipeline):
    synthInvV1/data_pipeline/data/audio/

V3 spectrograms (fine/mid/coarse .npy):
    synthInvV3/data_pipeline/data/spectrograms/multiscale/

V3 splits (single split):
    synthInvV3/data_pipeline/data/splits/split_0/
        train_norm.jsonl   (133,994 rows)
        eval_norm.jsonl    (16,803 rows)
        test_norm.jsonl    (16,775 rows)

V3 checkpoints:
    synthInvV3/checkpoints/{model_name}/best_{model_name}.pt
    synthInvV3/checkpoints/{model_name}/training_log.txt
    synthInvV3/checkpoints/{model_name}/test_results.txt
```

**Note:** V3 raw WAV files have been deleted to free disk space. Only mel .npy files remain.
The synthInvV1/audio/ WAVs (V2-era, original renders) are still present.

---

## JSONL Key Names (V3 normalized rows)

```
spec_fine_norm_path, spec_mid_norm_path, spec_coarse_norm_path,
pitch_norm, normalized_params (dict of 16 params), audio_file_path, midi_note
```

No `harmonic_vec_path` field (removed in V3 mel extraction).

---

## V2 Baseline Results (for comparison)

| Model | Mean Test MAE | Best Split MAE |
|---|---|---|
| convnext-tiny-v2 (30 ep) | 0.0667 ± 0.0007 | 0.0653 (split 4) |

**V3 target:** < 0.060 mean MAE.

Early signal (convnext-tiny-v2 epoch 8/40): eval MAE = 0.0689
(V2 was at ~0.070 at epoch 8, so V3 is on a comparable or better trajectory)

Hardest parameters in V2 (most room for improvement):
- `oscillator_2_wave_frame`: 0.1491
- `oscillator_1_wave_frame`: 0.1208
- `oscillator_2_level`: 0.1073
- `oscillator_1_unison_voices`: 0.0987
- `oscillator_1_level`: 0.0969
