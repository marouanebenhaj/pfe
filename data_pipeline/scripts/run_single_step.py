# scripts/run_single_step.py

import sys
from src.pipeline.step1_extract_all_parameters import run_step1
from src.pipeline.step2_filter_study_parameters import run_step2
from src.pipeline.step3_extract_discrete_values import run_step3
from src.pipeline.step4_generate_presets import run_step4
from src.pipeline.step5_generate_audio import run_step5
from src.pipeline.step6_remove_silent_clips import run_step6_filter_silence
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
    else:
        logger.error(f"Unknown step: {step}")
        sys.exit(1)

    logger.info(f"Step {step} completed ✅")

if __name__ == "__main__":
    main()
