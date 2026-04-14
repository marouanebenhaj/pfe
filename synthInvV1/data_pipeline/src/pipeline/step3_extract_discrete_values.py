from src.utils.vital_interface import extract_discrete_values
from src.utils.logger import get_logger

logger = get_logger(__name__)

def run_step3():
    success = extract_discrete_values()
    if success:
        logger.info("Step3 completed: All discrete values are extracted.")
    else:
        logger.error("Step3 failed!")

if __name__ == "__main__":
    run_step3()
