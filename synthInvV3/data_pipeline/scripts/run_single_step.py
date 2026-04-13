"""
Run a single pipeline step by number.
Usage (from synthInvV2/data_pipeline/):
    python scripts/run_single_step.py 7
    python scripts/run_single_step.py 10 --recompute_stats
"""
import sys
import argparse
from pathlib import Path

_data_pipeline_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_data_pipeline_root))           # for config.*
sys.path.insert(0, str(_data_pipeline_root / "src"))   # for src.pipeline.*

from src.pipeline.step6_remove_silent_clips import run_step6_filter_silence
from src.pipeline.step7_audio_to_mels import run_step7_multiscale_preprocessing
from src.pipeline.step8_convert_to_numbers import step8_convert_to_number
from src.pipeline.step9_split_data import run_step9_multi_split
from src.pipeline.step10_normalize import step10_normalize


def main():
    p = argparse.ArgumentParser(description="Run a single synthInvV2 pipeline step.")
    p.add_argument("step", type=int, choices=[6, 7, 8, 9, 10], help="Step number to run")
    p.add_argument("--recompute_stats", action="store_true",
                   help="(step 10) Force recompute mel normalization stats")
    p.add_argument("--overwrite", action="store_true",
                   help="(step 7) Re-extract spectrograms even if files exist")
    args = p.parse_args()

    if args.step == 6:
        run_step6_filter_silence()
    elif args.step == 7:
        run_step7_multiscale_preprocessing(overwrite=args.overwrite)
    elif args.step == 8:
        step8_convert_to_number()
    elif args.step == 9:
        run_step9_multi_split()
    elif args.step == 10:
        step10_normalize(recompute_stats=args.recompute_stats)

if __name__ == "__main__":
    main()
