from src.utils.vital_interface import filter_study_parameters
from src.utils.logger import get_logger

logger = get_logger(__name__)

def run_step2():
    success = filter_study_parameters()
    if success:
        logger.info("Step2 completed: Study parameters filtered.")
    else:
        logger.error("Step2 failed!")

if __name__ == "__main__":
    run_step2()
