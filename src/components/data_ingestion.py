
import pandas as pd
import sys
from pathlib import Path

from src.logger import get_logger
from src.exception import CustomException

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DATA_PATH = ROOT_DIR / "data" / "raw" / "online_retail_II.xlsx"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_PATH = OUTPUT_DIR / "retail_combined.csv"

logger = get_logger(__name__)


class DataIngestion:

    def initiate_data_ingestion(self):
        try:
            logger.info("Starting data ingestion")

            if not RAW_DATA_PATH.exists():
                raise FileNotFoundError(
                    f"Dataset not found: {RAW_DATA_PATH}"
                )

            sheets = pd.read_excel(
                RAW_DATA_PATH,
                sheet_name=None
            )

            retail = pd.concat(
                sheets.values(),
                ignore_index=True
            )

            expected_columns = [
                "Invoice", "StockCode", "Description", "Quantity",
                "InvoiceDate", "Price", "Customer ID", "Country"
            ]

            missing_columns = [
                col for col in expected_columns
                if col not in retail.columns
            ]

            if missing_columns:
                raise ValueError(
                    f"Missing columns: {missing_columns}"
                )

            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            retail.to_csv(OUTPUT_PATH, index=False)

            logger.info(
                f"Data ingestion completed. Shape: {retail.shape}"
            )

            return retail

        except Exception as e:
            logger.exception("Data ingestion failed")
            raise CustomException(e, sys)


if __name__ == "__main__":

    ingestion = DataIngestion()
    retail = ingestion.initiate_data_ingestion()

    print("Data ingestion completed successfully!")
    print("Dataset shape:", retail.shape)
    print("Output saved at:", OUTPUT_PATH)
