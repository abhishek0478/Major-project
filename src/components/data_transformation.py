
import pandas as pd
import sys
from pathlib import Path

from src.logger import get_logger
from src.exception import CustomException

ROOT_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = ROOT_DIR / "data" / "processed" / "retail_combined.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"

CLEANED_PATH = OUTPUT_DIR / "retail_cleaned.csv"
INVOICE_PATH = OUTPUT_DIR / "invoice_level.csv"

logger = get_logger(__name__)


class DataTransformation:

    def initiate_data_transformation(self):
        try:
            logger.info("Starting data transformation")

            if not INPUT_PATH.exists():
                raise FileNotFoundError(
                    f"Input dataset not found: {INPUT_PATH}"
                )

            retail = pd.read_csv(
                INPUT_PATH,
                parse_dates=["InvoiceDate"]
            )

            logger.info(
                f"Original dataset shape: {retail.shape}"
            )

            clean_retail = retail[
                retail["Customer ID"].notna()
            ].copy()

            clean_retail = clean_retail[
                ~clean_retail["Invoice"].astype(str).str.startswith("C")
            ]

            clean_retail = clean_retail[
                (clean_retail["Quantity"] > 0) &
                (clean_retail["Price"] > 0)
            ].copy()

            clean_retail["LineValue"] = (
                clean_retail["Quantity"] *
                clean_retail["Price"]
            )

            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

            clean_retail.to_csv(
                CLEANED_PATH,
                index=False
            )

            logger.info(
                f"Cleaned dataset shape: {clean_retail.shape}"
            )

            invoices = (
                clean_retail.groupby(
                    ["Customer ID", "Invoice"],
                    as_index=False
                )
                .agg(
                    InvoiceDate=("InvoiceDate", "min"),
                    InvoiceValue=("LineValue", "sum"),
                    ItemsPurchased=("Quantity", "sum"),
                    ProductTypes=("StockCode", "nunique")
                )
            )

            invoices.to_csv(
                INVOICE_PATH,
                index=False
            )

            logger.info(
                f"Invoice-level dataset shape: {invoices.shape}"
            )

            logger.info(
                "Data transformation completed successfully"
            )

            return clean_retail, invoices

        except Exception as e:
            logger.exception("Data transformation failed")
            raise CustomException(e, sys)


if __name__ == "__main__":

    transformation = DataTransformation()

    clean_retail, invoices = (
        transformation.initiate_data_transformation()
    )

    print("Data transformation completed successfully!")
    print("Cleaned dataset shape:", clean_retail.shape)
    print("Invoice-level dataset shape:", invoices.shape)
    print("Cleaned data saved at:", CLEANED_PATH)
    print("Invoice data saved at:", INVOICE_PATH)
