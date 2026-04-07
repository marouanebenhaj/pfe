import json
import re
from pathlib import Path
from typing import Dict, Any, List, Tuple
from config.parameters_config import STUDY_PARAMETERS
from src.utils.logger import get_logger

logger = get_logger(__name__)

_RE_SECS = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?:sec|secs)\s*$", re.IGNORECASE)
_RE_SEMITONES = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*(?:semitone|semitones)\s*$", re.IGNORECASE)
_RE_VOICES = re.compile(r"^\s*(\d+)\s*v\s*$", re.IGNORECASE)


def _parse_param_value(v: Any, key: str) -> Any:
    if isinstance(v, (int, float)):
        return v
    if not isinstance(v, str):
        return v
    s = v.strip()
    m = _RE_SECS.match(s)
    if m:
        try: return float(m.group(1))
        except ValueError: return v
    m = _RE_SEMITONES.match(s)
    if m:
        try: return float(m.group(1))
        except ValueError: return v
    if key.endswith("_unison_voices"):
        m = _RE_VOICES.match(s)
        if m:
            try: return int(m.group(1))
            except ValueError: return v
    try:
        return float(s)
    except ValueError:
        return v


def convert_row_params_to_numeric(row: Dict[str, Any], keep_raw: bool = True) -> Dict[str, Any]:
    out = dict(row)
    raw_params = dict(out.get("raw_params", {})) if keep_raw else {}
    for k in STUDY_PARAMETERS:
        if k in row:
            if keep_raw:
                raw_params[k] = row[k]
            out[k] = _parse_param_value(row[k], k)
    if keep_raw:
        out["raw_params"] = raw_params
    return out


def convert_file_to_numeric(
    source_path: Path,
    out_path: Path,
    keep_raw: bool = True,
) -> Tuple[int, int]:
    if not source_path.exists():
        logger.error(f"[convert] Source file not found: {source_path}")
        return (0, 0)

    total = 0
    converted = 0
    tmp = out_path.with_suffix(".tmp")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with source_path.open("r", encoding="utf-8") as f_in, tmp.open("w", encoding="utf-8") as f_out:
        for line in f_in:
            s = line.strip()
            if not s:
                continue
            try:
                row = json.loads(s)
            except json.JSONDecodeError:
                logger.warning("[convert] Skipping malformed JSON line")
                continue
            total += 1
            new_row = convert_row_params_to_numeric(row, keep_raw=keep_raw)
            changed = any(
                (k in row and isinstance(row[k], str) and isinstance(new_row.get(k), (int, float)))
                for k in STUDY_PARAMETERS
            )
            if changed:
                converted += 1
            f_out.write(json.dumps(new_row, ensure_ascii=False) + "\n")

    tmp.replace(out_path)
    logger.info(f"[convert] Done. total={total} converted_rows={converted} -> {out_path.name}")
    return (total, converted)
