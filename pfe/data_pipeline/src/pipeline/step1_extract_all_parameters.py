from config.file_paths import VITAL_ALL_PARAMETERS
from src.utils.vital_interface import extract_vital_parameters
from src.utils.logger import get_logger

logger = get_logger(__name__)

def run_step1():
    success = extract_vital_parameters(VITAL_ALL_PARAMETERS)
    if success:
        logger.info("Step1 completed: All Vital parameters extracted.")
    else:
        logger.error("Step1 failed!")

if __name__ == "__main__":
    run_step1()
