"""
Preset-level train/val/test split for V3.

WHY PRESET-LEVEL:
  Each preset is rendered at 3 MIDI notes (step5b). If we split at the sample
  level, the same preset's renders can land in both train and test — the model
  has already seen those exact parameters, so the test MAE is artificially low.
  Splitting by preset group (all renders of a preset go to the same partition)
  prevents this leakage entirely.

HOW THE GROUP KEY IS COMPUTED:
  hash( sorted synth-parameter fields, excluding midi_note and pipeline metadata )
  This is deterministic and doesn't require a stored group ID in the JSONL.

SPLIT RATIOS:
  80 / 10 / 10  train / val / test  (single split — no k-fold CV needed at 127k)
"""

import json
import hashlib
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Fields added by the pipeline that are NOT synth parameters
_METADATA_KEYS = {
    "timbre_name", "preset_id", "midi_note",
    "audio_file_path",
    "spec_fine_path", "spec_mid_path", "spec_coarse_path",
    "spec_fine_norm_path", "spec_mid_norm_path", "spec_coarse_norm_path",
}

# The 16 study parameters (canonical order from parameters_config.py)
_PARAM_KEYS = [
    "oscillator_1_wave_frame", "oscillator_1_level", "oscillator_1_unison_voices",
    "oscillator_1_unison_detune", "oscillator_2_wave_frame", "oscillator_2_level",
    "oscillator_2_transpose", "sample_level", "envelope_1_attack", "envelope_1_decay",
    "filter_1_cutoff", "filter_1_resonance", "modulation_1_amount",
    "envelope_2_attack", "envelope_2_decay", "reverb_mix",
]


def _preset_group_key(row: Dict) -> str:
    """
    Hash of the 16 synth parameter values — identical across all MIDI-note
    renders of the same preset.  Falls back to hashing all non-metadata fields
    if a parameter key is missing (handles rows from step5 that predate V3).
    """
    try:
        param_vals = {k: row[k] for k in _PARAM_KEYS if k in row}
        payload = json.dumps(param_vals, sort_keys=True)
    except Exception:
        payload = json.dumps(
            {k: v for k, v in sorted(row.items()) if k not in _METADATA_KEYS},
            sort_keys=True,
        )
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def _timbre_of(row: Dict) -> str:
    return str(row.get("timbre_name", "unknown")).lower()


def read_jsonl(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    if not path.exists():
        logger.error(f"[split] File not found: {path}")
        return rows
    with path.open("r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                logger.warning(f"[split] Malformed JSON at line {ln} in {path.name}")
    return rows


def write_jsonl_atomic(rows: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def preset_level_split(
    rows: List[Dict],
    train_ratio: float = 0.80,
    val_ratio:   float = 0.10,
    test_ratio:  float = 0.10,
    seed: int = 42,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Groups rows by preset (all renders of same preset share a group key),
    stratifies groups by timbre, then assigns 80/10/10 to train/val/test.
    All rows in a group always go to the same partition — no leakage.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    # Build {group_key -> [row_indices]}
    groups: Dict[str, List[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        groups[_preset_group_key(row)].append(i)

    # Stratify groups by timbre
    timbre_groups: Dict[str, List[str]] = defaultdict(list)
    for gkey, idxs in groups.items():
        timbre = _timbre_of(rows[idxs[0]])
        timbre_groups[timbre].append(gkey)

    rng = random.Random(seed)

    train_idx, val_idx, test_idx = [], [], []

    for timbre, gkeys in timbre_groups.items():
        rng.shuffle(gkeys)
        n = len(gkeys)
        n_test = max(1, round(n * test_ratio))
        n_val  = max(1, round(n * val_ratio))
        # Ensure at least 1 group in train
        if n_test + n_val >= n:
            n_val  = max(0, n - n_test - 1)
        n_train = n - n_val - n_test

        te_keys = gkeys[:n_test]
        va_keys = gkeys[n_test:n_test + n_val]
        tr_keys = gkeys[n_test + n_val:]

        for gk in tr_keys:
            train_idx.extend(groups[gk])
        for gk in va_keys:
            val_idx.extend(groups[gk])
        for gk in te_keys:
            test_idx.extend(groups[gk])

        logger.info(
            f"  timbre={timbre:8s}  groups={n}  "
            f"train={len(tr_keys)}  val={len(va_keys)}  test={len(te_keys)}"
        )

    train_rows = [rows[i] for i in train_idx]
    val_rows   = [rows[i] for i in val_idx]
    test_rows  = [rows[i] for i in test_idx]

    n_groups = len(groups)
    logger.info(
        f"[split] Preset groups total: {n_groups}  "
        f"train={len(train_rows)}  val={len(val_rows)}  test={len(test_rows)}  "
        f"(rows total={len(rows)})"
    )

    return train_rows, val_rows, test_rows


def split_from_file(
    source_path: Path,
    train_out:   Path,
    eval_out:    Path,
    test_out:    Path,
    train_ratio: float = 0.80,
    val_ratio:   float = 0.10,
    test_ratio:  float = 0.10,
    seed: int = 42,
    # kept for API compat with any callers that pass these — ignored in V3
    min_train_per_bucket: int = 1,
    log_breakdown: bool = True,
) -> bool:
    rows = read_jsonl(source_path)
    if not rows:
        logger.error(f"[split] No rows in {source_path}")
        return False

    logger.info(f"[split] Loaded {len(rows)} rows from {source_path.name}")
    logger.info("[split] Splitting at PRESET level (leakage-free for multi-MIDI dataset)")

    train_rows, val_rows, test_rows = preset_level_split(
        rows,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    if not train_rows:
        logger.error("[split] Train partition is empty — aborting.")
        return False

    write_jsonl_atomic(train_rows, train_out)
    write_jsonl_atomic(val_rows,   eval_out)
    write_jsonl_atomic(test_rows,  test_out)

    logger.info(
        f"[split] Written:  train={len(train_rows)}  "
        f"eval={len(val_rows)}  test={len(test_rows)}"
    )
    return True
