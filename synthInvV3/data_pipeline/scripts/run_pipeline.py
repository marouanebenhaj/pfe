"""
Run data pipeline steps 6-10 for synthInvV2.
Execute from synthInvV2/data_pipeline/:  python scripts/run_pipeline.py
"""
import sys
from pathlib import Path

# Allow imports from data_pipeline root
_data_pipeline_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_data_pipeline_root))           # for config.*
sys.path.insert(0, str(_data_pipeline_root / "src"))   # for src.pipeline.*

from src.pipeline.step6_remove_silent_clips import run_step6_filter_silence
from src.pipeline.step7_audio_to_mels import run_step7_multiscale_preprocessing
from src.pipeline.step8_convert_to_numbers import step8_convert_to_number
from src.pipeline.step9_split_data import run_step9_multi_split
from src.pipeline.step10_normalize import step10_normalize

STEPS = [
    (6, "Silence filtering",               run_step6_filter_silence),
    (7, "Multi-scale mel extraction",      lambda: run_step7_multiscale_preprocessing(overwrite=True)),
    (8, "Convert params to numeric",       step8_convert_to_number),
    (9, "Preset-level 80/10/10 split",      run_step9_multi_split),
    (10, "Normalize spectrograms + params", lambda: step10_normalize(recompute_stats=True)),
]

if __name__ == "__main__":
    print("=" * 55)
    print(" synthInvV3 Data Pipeline — Steps 6-10")
    print("=" * 55)

    for step_num, step_name, step_fn in STEPS:
        print(f"\n[Step {step_num}] {step_name}...")
        try:
            result = step_fn()
            if result is False:
                print(f"  [FAILED] Step {step_num} failed. Stopping.")
                break
            print(f"  [OK] Step {step_num} done.")
        except Exception as e:
            print(f"  [FAILED] Step {step_num} raised: {e}")
            raise

    print("\nPipeline finished.")
