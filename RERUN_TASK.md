# RERUN TASK: re-render V2 data, train the V1/V2 ladder, evaluate on a fresh set E

You are Claude Code running on my desktop PC (RTX 5050, 8 GB VRAM). The repo is `Documents/pfe`. Before you touch
anything, read this whole file, then `CLAUDE.md`, `synthInvV2/CLAUDE.md` and `synthInvV3/CLAUDE.md`, and the code
named below. The numbers you produce go into a paper (EUSIPCO 2027), so these rules hold everywhere:

- **Never invent, estimate or "fill in" a number.** Every value in a CSV must come from a run you did.
  If something fails, write that down in the log and leave it out of the CSV.
- **Ask me before changing any decision in this file** (recipe, arms, set E design). That includes cases where
  you think a change would be better. Say what you would change and why, then wait.
- Report problems plainly. If a sanity check fails, stop and tell me. Do not work around it silently.
- Keep a running log in `results_rerun/LOG.md`: what you ran, when, how long it took, versions, every deviation.

---

## Step 0: unpack the bundle (may arrive later)

**If the bundle is not in the repo root yet, do not wait for it.** Start with §2 (environment) and §3 (code changes;
run the strict V3-checkpoint load test later, once the bundle is in). If I hand you
`combined_no_silence.jsonl` and the `split_{0..4}` folders separately, put them under `rerun_inputs/` at the paths
in the table below and go on with §4 (rendering). §5 and §7 need the bundle's checkpoints, so pause there until it
arrives and tell me.

When it arrives: I will give you `synthinv_rerun_bundle.zip`. Its paths are **relative to the repo root**, so extract it at the
root of `Documents/pfe` (merge into existing folders, overwrite nothing that exists without telling me):

| Bundle path | What it is |
|---|---|
| `synthInvV3/checkpoints/{convnext-tiny-v2, convnext-tiny-v2-nopitch, ast-small-v2, ast-small-v2-nopitch}/best_*.pt` + `training_log.txt` | the 4 old V3 models |
| `synthInvV3/data_pipeline/data/splits/{mel_stats_fine,mel_stats_mid,mel_stats_coarse}.npz`, `param_scalers.json` | V3 normalisation stats (read by `synthInvV3/models/inference.py::load_mel_stats`) |
| `synthInvV2/checkpoints/{convnext-tiny-v2, ast-small-v2}/best_*_split_0.pt` | old V2 split-0 models, for the §5 sanity check only |
| `rerun_inputs/v2_dataset/combined_no_silence.jsonl` | the 42,520 V2 presets (params + exact MIDI note) |
| `rerun_inputs/v2_old_splits/split_{0..4}/{train,eval,test}.jsonl`, `mel_stats_*.npz`, `param_scalers.json` | the exact old 5 splits and their old stats |
| `SHA256SUMS.txt` | checksums of every file above |

After extracting:
1. Verify every checksum in `SHA256SUMS.txt` (paths in it are relative to the repo root). Report any mismatch.
2. Add `rerun_inputs/` to `.gitignore`. `.pt`, `.npz` and data dirs are already ignored; check `git status` shows none of
   the bundle files.
3. Move `SHA256SUMS.txt` to `rerun_inputs/`.
4. Do not modify anything under `rerun_inputs/`. It is read-only reference input.

The Vital base preset (`synthInvV1/vital_moog_style.vstpreset`) is already in the repo and is the same one used
originally.

## 0. Background (what happened and why)

- SynthInv predicts 16 Vital synth parameters from audio. V1 = single mel scale. V2 adds a grouped head,
  2× oscillator loss weight, FiLM pitch conditioning, and a 3-scale mel input. V3 = the V2 model trained on the same
  presets rendered at 3–4 notes each, plus SpecAugment and weight decay 5e-3.
- The rendered audio and spectrograms were lost. **The preset definitions and splits were not lost.** They are in
  the bundle under `rerun_inputs/` (originally from OneDrive `synthInvV2/data_pipeline/data/`):
  - `dataset/combined_no_silence.jsonl`: 42,520 records. Each has `preset_id`, `timbre`, all 16 parameter values
    in Vital units (some as strings like `"0.0501842 secs"`, `"-27.808 semitones"`, `"2v"`), `midi_note`, and silence
    diagnostics. The `audio_file_path` points to an old machine; ignore it.
  - `v2_old_splits/split_{0..4}/{train,eval,test}.jsonl` (+ `mel_stats_*.npz`, `param_scalers.json`):
    the exact old 5 re-splits (80/10/10, stratified by timbre × octave, seeds 42+i).
- The **old V3 checkpoints** and their normalisation stats come from the bundle and sit in their normal repo places
  (Step 0 table). The V3 scalers were verified identical to the OneDrive `V3scalers` copy.
- Old reference results: old V2 ConvNeXt-T FiLM test MAE = 0.0665 ± 0.0003 over 5 splits
  (`synthInvV2/checkpoints/convnext-tiny-v2/test_results.txt`). Old shared N=100 set and its results:
  `synthInvV3/eval_results/{shared_eval_set.json, results.json, summary.csv}`.

## 1. The study design (decided, do not change without asking)

Two backbones: **ConvNeXt-T** (`convnext_tiny_in22k`) and **ViT-S** (`vit_small_patch16_224`). Four arms each, so
**8 arms × 5 splits = 40 training runs**, all on the re-rendered V2 data and the old 5 splits:

| Arm id | Input | Head | Loss | Pitch | Measures |
|---|---|---|---|---|---|
| `v1-nopitch` | mid scale only | flat | uniform | none | V1 without pitch |
| `v1-film` | mid scale only | flat | uniform | FiLM | V1 with pitch → pitch effect |
| `v2mid-film` | mid scale only | grouped | 2× osc weight | FiLM | V1 → V2 head + loss effect |
| `v2-film` | 3 scales | grouped | 2× osc weight | FiLM | multiscale effect (vs `v2mid-film`) |

- **Pitch is FiLM or nothing.** The concat pitch path is dropped from the project (see §3.2).
- All arms run in the **V2 codebase** (`synthInvV2/`). Do not use the old `synthInvV1/models` code for training. That
  keeps the data loader, stem init and recipe identical across arms. "V1" here means the V1 *configuration*.
- Mid scale = n_fft 2048, hop 512, the same as the V1 mel. Single-scale arms use the 1-channel stem exactly as the
  existing `*-mid` presets do.

**Recipe, identical for every arm** (only LR/batch differ by backbone, exactly as in the original V2/V3 runs):

| | ConvNeXt-T | ViT-S |
|---|---|---|
| Effective batch | 384 (= 128 × 3 accumulation steps) | 256 (= 128 × 2) |
| LR (head; backbone × 0.1) | 2e-3 | 1.5e-3 |
| Epochs | 40 | 40 |
| Weight decay | 5e-3 | 5e-3 |
| Scheduler | OneCycleLR, pct_start 0.3, stepped per optimizer step | same |
| Loss | SmoothL1 β = 0.02 (weighted only in v2 arms) | same |
| AMP | yes; **no** `torch.compile` | same |
| Seed | 42 + split index (Python, NumPy, torch) | same |
| Best checkpoint | min eval MAE per split | same |

If micro-batch 128 does not fit in 8 GB for some arm, drop to 64 and double the accumulation steps (effective
batch unchanged). Log it.

## 2. Environment

1. The RTX 5050 is Blackwell (sm_120). The pinned PyTorch 2.5.1/cu121 **does not support it**. Make a fresh venv
   (Python 3.11 or 3.12) and install PyTorch ≥ 2.7 for CUDA 12.8:
   `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128`, then the rest of
   `synthInvV2/requirements.txt` (without its torch pins), with `timm`, `librosa`, `pedalboard`, `soundfile`, `scipy`.
   Verify with `torch.cuda.get_device_capability()` and a tiny matmul on the GPU.
2. Check that Vital is installed at the path in `synthInvV2/data_pipeline/config/vital_config.py`
   (`C:\Program Files\Common Files\VST3\Vital.vst3`). Check that `synthInvV1/vital_moog_style.vstpreset` exists
   (a copy is also in OneDrive root). Render one test note through pedalboard.
3. Log the versions of Python, torch, CUDA, timm, librosa, pedalboard and Vital in `LOG.md`.

## 3. Code changes (make them on a new branch `rerun-nov2026`)

### 3.1 Recipe plumbing (`synthInvV2/models/train.py`)
- Add `--accum_steps` (gradient accumulation). Make OneCycleLR's `steps_per_epoch` equal the number of
  *optimizer* steps. Handle GradScaler correctly with accumulation, and clip grads (max_norm 1.0) before each
  optimizer step, as now.
- Seed Python/NumPy/torch with `seed + split_idx` at the start of each split. Set DataLoader worker seeding.
- Move `weighted_loss` **into the preset config** (a field on the config dataclass) so an arm cannot be run with the
  wrong loss by forgetting a CLI flag. Keep the CLI flag only as an override that errors if it disagrees with the preset.
- Write `run_config.json` in each checkpoint dir: all args, the resolved preset config, git commit hash, torch
  version, GPU name, start/end time per split.
- Make the `--compile` default off. Keep `--start_split` resume working.
- Make checkpoint dirs not overwrite old ones: use `synthInvV2/checkpoints_rerun/{preset}/`.

### 3.2 Presets and the concat removal (`synthInvV2/models/models.py`, and the same in `synthInvV3/models/models.py` if shared)
- Remove the concat pitch path: `use_pitch=True` now always means FiLM. Delete the `use_film` flag and the
  `convnext-tiny-v2-nofilm` preset, and update docstrings/CLAUDE.md. **Constraint: the old V3 checkpoints must still
  load with `strict=True`.** Verify this for all four before and after the change.
- Add the 8 arm presets (names are a suggestion; keep them consistent everywhere):
  `convnext-tiny-v1-nopitch`, `convnext-tiny-v1-film`, `convnext-tiny-v2mid-film`, `convnext-tiny-v2-film`, and the
  same four with `ast-small-` (ViT-S). Map them to: multiscale, grouped head, weighted loss, use_pitch as in the
  table in §1.
- Print and log the parameter count of each arm.

### 3.3 Tests
Add a quick test or script that builds each of the 8 presets and runs one forward + backward pass on a random batch
of the right shape. It should also load the 4 V3 checkpoints strictly. Run it before training.

## 4. Re-render the V2 dataset (exact presets, exact notes)

1. Inputs: `rerun_inputs/v2_dataset/combined_no_silence.jsonl` and `rerun_inputs/v2_old_splits/`. Write all new
   outputs (WAVs, spectrograms, new splits) to the normal gitignored pipeline dirs, never into `rerun_inputs/`.
2. Write `scripts/render_from_jsonl.py` (or extend the V1 render code in
   `synthInvV1/data_pipeline/src/utils/render_audio.py`). For each record: load Vital with the base preset, set the
   16 parameters from the record (reuse the existing float-extraction/snapping utilities for unit strings), render
   `midi_note` at velocity 100 for 4 s at 44.1 kHz, buffer 512, exactly like the original renderer, and write the WAV.
   **Do not draw a random note. Use the stored one.** Make it resumable, and parallel across processes (one Vital
   instance per process).
3. **Determinism check first:** render 20 presets twice and report max abs sample difference. Then compare the
   silence diagnostics you recompute (`silence_rms_db`, `silence_peak_db`, …) with the stored ones on 200 records.
   If they disagree beyond rounding, **stop and tell me**. That would mean the render path differs from the original.
4. Render all 42,520. Records that now come out silent: count them, list them in the log, and keep them in the
   splits anyway (do not change split membership). Tell me the count.
5. Extract the 3 mel scales with the V2 pipeline code (`synthInvV2/data_pipeline`, steps 7–10, config in
   `parameters_config.py::MULTISCALE_CONFIG`). **Keep the old split membership exactly**: build each split from the
   old `split_i/{train,eval,test}.jsonl` preset_ids. If you instead re-run step 9, assert that its output matches
   the old files preset_id by preset_id. Fit normalisation stats on each new train split. Write them next to the
   new splits and compare them with the old `mel_stats_*.npz` (they should be close; report the max difference).
6. Keep the WAVs. They are needed for set E checks and possibly the optional control (§9).

## 5. Pipeline sanity check with the old models (before training)

The old shared N=100 set (`synthInvV3/eval_results/shared_eval_set.json`) lies in the old V2 split-0 test and the
V3 test. After re-rendering, run the **old V3 checkpoints** (normalised with the V3 stats) on those 100 clips, and
compare their MAE with the old `results.json`/`summary.csv`. Also run the old V2 split-0 checkpoints from the bundle
(`synthInvV2/checkpoints/{convnext-tiny-v2, ast-small-v2}/best_*_split_0.pt`) on the full re-rendered split-0 test
set, normalised with the **old** split-0 stats (`rerun_inputs/v2_old_splits/split_0/mel_stats_*.npz`), and compare
with their split-0 test MAE in `synthInvV2/checkpoints/*/test_results.txt`.
Report both comparisons in the log. A large gap means the re-render or feature extraction differs: **stop and tell
me**.

## 6. Training

1. Time one epoch of `convnext-tiny-v2-film` and of `ast-small-v2-film` (split 0). Project the total time for all
   40 runs and **report it to me before launching the rest**.
2. Order (so the most important comparison finishes first):
   `convnext-tiny-v2-film` → `convnext-tiny-v2mid-film` → `convnext-tiny-v1-film` → `convnext-tiny-v1-nopitch` →
   then the four `ast-small-*` arms in the same order. All 5 splits per arm.
3. Run training in the background with a `.bat` (ASCII only, no non-ASCII chars; that broke CMD before) that
   resumes with `--start_split`. Log to file. Survive reboots by re-running the bat.
4. After each arm: run `synthInvV2/models/test.py` in MAE-only mode (`--mss_subset 0`) on each split's test set.
   Append to `results_rerun/arms_splits.csv` (schema in §8).
5. Early checkpoint: after `convnext-tiny-v2-film` finishes, report its mean ± sample std (ddof=1) test MAE and
   compare it with the old 0.0665 ± 0.0003.

## 7. Set E: 1,000 fresh presets unseen by every model

V3 was trained on these same 42,520 presets (re-split differently), so a held-out set for both V2 and V3 must be
**newly generated presets**.

1. **Rebuild the timbre ranges.** The original `timbre_ranges/{timbre}_params.json` files are lost (gitignored).
   First read `synthInvV1/data_pipeline/src/utils/presets.py` and `step4_generate_presets.py` to see exactly how presets
   were sampled (uniform per parameter? in which units? which parameters are constrained per timbre? how discrete
   snapping works). Then, per timbre, take the per-parameter min/max of the 42,520 records as the reconstructed
   range, and the min/max `midi_note` as the note range. Check that each parameter's within-timbre histogram looks
   uniform (a KS test against uniform on [min, max]). If any parameter clearly is not uniform, **tell me before going
   on**. Save the reconstructed ranges to `results_rerun/timbre_ranges_reconstructed/` and add them to git this time.
2. Generate with a fixed seed (e.g. 2027) and the original generator logic: **200 presets per timbre** (bass, lead,
   pad, percs, random). Render each at **one note drawn uniformly from that timbre's note range**. Apply the same
   silence filter as the original pipeline. Keep drawing until there are 200 non-silent clips per timbre, and log
   how many were rejected. Check that no generated preset equals any of the 42,520 (exact match on all 16
   snapped values). Save `results_rerun/setE_clips.csv` with `clip_id,timbre,midi_note,<16 params in Vital units>`.
3. Features: extract the 3 scales the same way. Normalise **per model**: new arms with their own split-0 train
   stats, old V3 models with the V3 stats. Feed every model features computed from the **set-E WAVs themselves**. Do
   not re-extract from a different render.
4. Models evaluated on E (12): the 8 new arms' **split-0** checkpoints + the 4 old V3 checkpoints.
5. For each model and clip: predict → denormalise (`param_scalers.json`) → snap discrete parameters → render through
   Vital at the clip's note with the same render function → MSS against the set-E WAV. Use `mss_loss` from
   `synthInvV3/models/eval_all.py` (do not change its definition: mean over n_fft {8192, 2048, 512, 128}, hop n/4, of
   spectral convergence + mean |log(S+1e-7) diff| on linear STFT magnitude, no loudness normalisation). Also record
   per-parameter absolute error in normalised [0, 1] space and the clip MAE.
6. Cache renders so a crash does not redo work. Write `results_rerun/evalE_per_clip.csv` (§8).

## 8. Output files (in `results_rerun/`, commit them; no WAV/NPY/PT in git)

Parameter column names are exactly the names in `PARAM_ORDER` (models.py), in that order.

- `arms_splits.csv`: `arm,backbone,multiscale,grouped_head,weighted_loss,pitch,split,test_mae,best_epoch,best_eval_mae,<16 per-param test MAE>`
  with `arm` in {v1-nopitch, v1-film, v2mid-film, v2-film}, `backbone` in {cnx, vit}, `pitch` in {none, film}.
- `evalE_per_clip.csv`: `model,clip_id,timbre,midi_note,mae,mss,<16 abs-error cols>` with `model` in
  {v1_cnx_nopitch, v1_cnx_film, v2mid_cnx_film, v2_cnx_film, v1_vit_nopitch, v1_vit_film, v2mid_vit_film,
  v2_vit_film, v3_cnx_film, v3_cnx_nopitch, v3_vit_film, v3_vit_nopitch}.
- `setE_clips.csv`, `timbre_ranges_reconstructed/`.
- `sanity_checks.md`: determinism, silence-diagnostic agreement, stats comparison, the §5 comparisons, the early
  checkpoint vs 0.0665.
- `training_curves/`: per arm/split, the epoch-wise train loss (SmoothL1, **not** MAE) and eval MAE as CSV.
  Call the train column `train_loss`, never "train MAE".
- `LOG.md`, plus every `run_config.json` copied under `results_rerun/run_configs/`.

Do not compute significance tests or write paper text. The analysis is done elsewhere from these CSVs.

## 9. Optional, ONLY if I say "run the control"

Single-scale time-coverage control: one scale with n_fft 2048 and hop chosen so 224 frames span the full 4 s
(hop ≈ 788), the `v2mid-film` config otherwise, ConvNeXt only, 5 splits. Arm id `ctrl-film`.

## 10. Out of scope

No out-of-domain set, no V3 retraining, no full-V3-test evaluation (the V3 test split is gone), no paper editing.

## 11. Git

Work on branch `rerun-nov2026`. Commit code changes and `results_rerun/` small files in logical commits. **Ask me
before pushing.** End commit messages with the attribution line your environment gives you.

## 12. Check in with me at these points

1. After the environment and code tests pass (§2–3).
2. After the determinism + silence checks (§4.3), and when the re-render finishes.
3. After the §5 sanity check.
4. With the epoch timing and the projected schedule (§6.1).
5. After `convnext-tiny-v2-film` finishes (§6.5).
6. Before generating set E, with the reconstructed ranges and uniformity check (§7.1).
7. When all CSVs are written: a short summary table of the mean ± std test MAE per arm/backbone, and of mean MAE
   and median MSS on E per model. Numbers only, no interpretation.
