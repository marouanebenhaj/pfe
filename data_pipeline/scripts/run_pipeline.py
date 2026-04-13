
from src.pipeline.step1_extract_all_parameters import run_step1
from src.pipeline.step2_filter_study_parameters import run_step2
from src.pipeline.step3_extract_discrete_values import run_step3
from src.pipeline.step4_generate_presets import run_step4
from src.pipeline.step5_generate_audio  import run_step5
from src.pipeline.step6_remove_silent_clips import run_step6_filter_silence
from src.pipeline.step7_audio_to_mels import run_step7_audio_to_mels
from src.pipeline.step8_convert_to_numbers import step8_convert_to_number as run_step8_convert_to_numbers
from src.pipeline.step9_split_data import run_step9_multi_split
from src.pipeline.step10_normalize import step10_normalize as run_step10_normalize
from src.utils.logger import get_logger
logger = get_logger(__name__)

def main():
    steps = [
        # ("Step 1: Extract all parameters", run_step1),
        # ("Step 2: Filter study parameters", run_step2),
        # ("Step 3: Extract discrete values", run_step3),
        # ("Step 4: Generate presets", run_step4),
        #("Step 5: Generate audio dataset", run_step5),
        ("Step 6: Remove silent clips", run_step6_filter_silence),
        ("Step 7: Convert audio to mel spectrograms", run_step7_audio_to_mels),
        ("Step 8: Convert strings to numbers", run_step8_convert_to_numbers),
        ("Step 9: splitting the dataset", run_step9_multi_split),
        ("Step 10: Normalize spectrograms", run_step10_normalize),
    ]
    
    for description, step_func in steps:
        logger.info(f"Starting {description}...")
        try:
            step_func()
            logger.info(f"{description} completed ✅")
        except Exception as e:
            logger.error(f"Error during {description}: {e}")
            break  
if __name__ == "__main__":
    main()
