# scripts/run_single_step.py

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.pipeline.step1_extract_all_parameters import run_step1
from src.pipeline.step2_filter_study_parameters import run_step2
from src.pipeline.step3_extract_discrete_values import run_step3
from src.pipeline.step4_generate_presets import run_step4
from src.pipeline.step5_generate_audio import run_step5
from src.pipeline.step6_remove_silent_clips import run_step6_filter_silence
from src.pipeline.step7_audio_to_mels import run_step7_audio_to_mels
from src.pipeline.step8_convert_to_numbers import step8_convert_to_number as run_step8_convert_to_numbers
from src.pipeline.step9_split_data import run_step9_multi_split
from src.pipeline.step10_normalize import step10_normalize as run_step10_normalize
from src.utils.logger import get_logger


logger = get_logger(__name__)

def main():
    if len(sys.argv) < 2:
        print("Usage: python scripts/run_single_step.py <step_number>")
        sys.exit(1)

    step = int(sys.argv[1])
    logger.info(f"Starting step {step}...")

    if step == 1:
        run_step1()
    elif step == 2:
        run_step2()
    elif step == 3:
        run_step3()
    elif step == 4:
        run_step4()
    elif step == 5:
        run_step5()
    elif step == 6:
        run_step6_filter_silence()
    elif step == 7:
        run_step7_audio_to_mels()
    elif step == 8:
        run_step8_convert_to_numbers()
    elif step == 9:
        run_step9_multi_split()
    elif step == 10:
        run_step10_normalize()
    else:
        logger.error(f"Unknown step: {step}")
        sys.exit(1)

    logger.info(f"Step {step} completed ✅")

if __name__ == "__main__":
    main()
