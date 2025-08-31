
from src.pipeline.step1_extract_all_parameters import run_step1
from src.pipeline.step2_filter_study_parameters import run_step2
from src.pipeline.step3_extract_discrete_values import run_step3
from src.pipeline.step4_generate_presets import run_step4
from src.utils.logger import get_logger

logger = get_logger(__name__)

def main():
    steps = [
        ("Step 1: Extract all parameters", run_step1),
        ("Step 2: Filter study parameters", run_step2),
        ("Step 3: Extract discrete values", run_step3),
        ("Step 4: Generate presets", run_step4)
    ]
    
    for description, step_func in steps:
        logger.info(f"Starting {description}...")
        try:
            step_func()
            logger.info(f"{description} completed ✅")
        except Exception as e:
            logger.error(f"Error during {description}: {e}")
            break  # Stop the pipeline if a step fails

if __name__ == "__main__":
    main()
