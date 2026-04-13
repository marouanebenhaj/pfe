
import logging
import os

# Create logs directory if it doesn’t exist
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "logs")
os.makedirs(LOG_DIR, exist_ok=True)

# Define log file path
LOG_FILE = os.path.join(LOG_DIR, "pipeline.log")

# Configure logging
logging.basicConfig(
    level=logging.INFO,  # Default level (you can switch to DEBUG if needed)
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler()  # Prints to console
    ]
)

# Function to get logger instance
def get_logger(name: str):
    return logging.getLogger(name)
