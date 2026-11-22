from src.logger import get_logger, LOG_FILE

logger = get_logger(__name__)

logger.info("Logger test started successfully.")
logger.warning("This is a sample warning.")
logger.error("This is a sample error.")

print("Logger test completed!")
print("Log file location:", LOG_FILE)