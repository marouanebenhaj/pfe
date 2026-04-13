import json
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict

from src.utils.logger import get_logger

logger = get_logger(__name__)


# ---------------- I/O ----------------
def read_jsonl(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    if not path.exists():
        logger.error(f"[split] Source file not found: {path}")
        return rows
    with path.open("r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                logger.warning(f"[split] Skipping malformed JSON at line {ln} in {path.name}")
    return rows


def write_jsonl_atomic(rows: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


# ---------------- Stratification ----------------
def strat_key(row: Dict) -> str:
    """
    Bucket key = timbre × octave (midi_note // 12).
    Falls back to 'unknown|octu' if fields are missing.
    """
    timbre = str(row.get("timbre", "unknown")).lower()
    midi = row.get("midi_note", None)
    try:
        midi = int(midi) if midi is not None else None
    except Exception:
        midi = None
    octave = "u" if midi is None else midi // 12
    return f"{timbre}|oct{octave}"


def _seeded_shuffle(items: List[int], seed: int) -> None:
    import random
    rng = random.Random(seed)
    rng.shuffle(items)


def _split_bucket_indices(
    idxs: List[int],
    val_ratio: float,
    test_ratio: float,
    seed: int,
    min_train: int = 1,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Deterministic split of one bucket. Ensures at least `min_train` in train when possible.
    Returns (train_idx, val_idx, test_idx) relative to the *global* index space.
    """
    _seeded_shuffle(idxs, seed)
    n = len(idxs)
    if n == 0:
        return [], [], []

    n_test = int(round(n * test_ratio))
    n_val  = int(round(n * val_ratio))

    # Avoid over-assigning to val/test; reserve min_train for train
    if n_test + n_val > n - min_train:
        overflow = (n_test + n_val) - (n - min_train)
        # Reduce val first, then test
        reduce_val = min(n_val, overflow)
        n_val -= reduce_val
        overflow -= reduce_val
        n_test = max(0, n_test - overflow)

    n_train = n - n_val - n_test
    if n_train < min_train and n > 0:
        # Take back from val then test
        need = min_train - n_train
        take_from_val = min(n_val, need)
        n_val -= take_from_val
        need -= take_from_val
        if need > 0:
            n_test = max(0, n_test - need)
        n_train = n - n_val - n_test

    test_idx = idxs[:n_test]
    val_idx  = idxs[n_test:n_test + n_val]
    train_idx = idxs[n_test + n_val:]

    return train_idx, val_idx, test_idx


# ---------------- Core API ----------------
def stratified_split_indices(
    rows: List[Dict],
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
    min_train_per_bucket: int = 1,
) -> Tuple[List[int], List[int], List[int]]:
    """
    Compute global index lists for (train, val, test) using stratification by timbre × octave.
    """
    buckets: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        buckets[strat_key(r)].append(i)

    train_idx_all: List[int] = []
    val_idx_all: List[int] = []
    test_idx_all: List[int] = []

    for key, idxs in buckets.items():
        tr, va, te = _split_bucket_indices(
            idxs, val_ratio, test_ratio, seed, min_train=min_train_per_bucket
        )
        train_idx_all.extend(tr)
        val_idx_all.extend(va)
        test_idx_all.extend(te)

    return train_idx_all, val_idx_all, test_idx_all


def rows_from_indices(rows: List[Dict], indices: List[int]) -> List[Dict]:
    return [rows[i] for i in indices]


def breakdown(rows: List[Dict]) -> Dict[str, int]:
    c = defaultdict(int)
    for r in rows:
        c[strat_key(r)] += 1
    return dict(sorted(c.items()))


def split_from_file(
    source_path: Path,
    train_out: Path,
    eval_out: Path,
    test_out: Path,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
    min_train_per_bucket: int = 1,
    log_breakdown: bool = True,
) -> bool:
    """
    High-level helper:
      - reads combined JSONL,
      - strat-splits,
      - writes train/eval/test JSONLs to the given output paths.
    """
    rows = read_jsonl(source_path)
    n_total = len(rows)
    if n_total == 0:
        logger.error(f"[split] No rows found in {source_path}")
        return False

    tr_idx, va_idx, te_idx = stratified_split_indices(
        rows, val_ratio=val_ratio, test_ratio=test_ratio,
        seed=seed, min_train_per_bucket=min_train_per_bucket
    )

    train_rows = rows_from_indices(rows, tr_idx)
    eval_rows  = rows_from_indices(rows, va_idx)
    test_rows  = rows_from_indices(rows, te_idx)

    if not train_rows:
        logger.error("[split] Train split is empty—aborting.")
        return False

    write_jsonl_atomic(train_rows, train_out)
    write_jsonl_atomic(eval_rows,  eval_out)
    write_jsonl_atomic(test_rows,  test_out)

    logger.info(
        f"[split] Done. total={n_total}  train={len(train_rows)}  eval={len(eval_rows)}  test={len(test_rows)}"
    )
    if log_breakdown:
        logger.info(f"[split] Train breakdown: {breakdown(train_rows)}")
        logger.info(f"[split] Eval  breakdown: {breakdown(eval_rows)}")
        logger.info(f"[split] Test  breakdown: {breakdown(test_rows)}")

    return True
