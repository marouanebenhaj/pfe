from src.utils.presets import generate_single_preset_from_timbre
from src.utils.presets import generate_presets_from_timbre_ranges
from src.utils.logger import get_logger

logger = get_logger(__name__)

def run_step4():
    #success = generate_single_preset_from_timbre(timbre_name="bass")
    success = generate_presets_from_timbre_ranges()
    if success:
        logger.info("Step4 completed: all presets are generated.")
    else:
        logger.error("Step3 failed!")

if __name__ == "__main__":
    run_step4()
