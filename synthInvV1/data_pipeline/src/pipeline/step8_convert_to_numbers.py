from pathlib import Path
from config.file_paths import DATASET_DIR
from src.preprocessing.convert_to_numeric import convert_file_to_numeric
from src.utils.logger import get_logger

logger = get_logger(__name__)

def step8_convert_to_number() -> bool:
    """
    Convert Vital parameter strings to numeric values in the combined dataset file,
    writing the numeric version next to it.
    """
    source_path = Path(DATASET_DIR) / "combined_with_specs.jsonl"
    out_path    = Path(DATASET_DIR) / "combined_with_specs_numeric.jsonl"

    logger.info(f"[step8] Converting parameters in {source_path.name} -> {out_path.name}")
    total, converted = convert_file_to_numeric(source_path, out_path, keep_raw=True)

    if total == 0:
        logger.error("[step8] No rows processed. Aborting.")
        return False

    logger.info(f"[step8] Finished. total rows={total}, converted={converted}")
    return True


if __name__ == "__main__":
    step8_convert_to_number()
