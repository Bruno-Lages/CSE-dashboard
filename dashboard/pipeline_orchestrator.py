"""
pipeline_orchestrator.py
------------------------
End-to-end ETL pipeline for CSE company financials.

Steps:
1. Scrape quarterly report PDFs from CSE.
2. Convert PDFs → structured JSON tables.
3. Extract financial metrics.
4. Merge new data into dataset.csv.
"""

import os
import pandas as pd
import numpy as np
import logging
from typing import List, Optional

import web_scrapper
import table_converter
import metrics_builder


# === CONFIGURATION ===
COMPANIES = ["DIPD.N0000", "REXP.N0000"]
DOCS_FOLDER = "docs"
TABLES_FOLDER = "tables"
DATA_FILE_PATH = "dataset.csv"


# === LOGGING SETUP ===
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    filename=os.path.join("logs", "pipeline.log"),
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# === UTILITY FUNCTIONS ===
def load_and_prepare_data(file_path: str) -> pd.DataFrame:
    """Load dataset safely and ensure sorting/consistency."""
    if not os.path.exists(file_path):
        logger.warning(f"No dataset found at {file_path}. A new one will be created.")
        return pd.DataFrame()

    df = pd.read_csv(file_path)
    if "Period" in df.columns:
        df["Period"] = pd.to_datetime(df["Period"], errors="coerce")
        df = df.sort_values(by=["Company", "Period"]).reset_index(drop=True)
    return df


# === MAIN ORCHESTRATION ===
def run_extraction_pipeline() -> Optional[pd.DataFrame]:
    """
    Executes the full extraction pipeline:
    1. Download new quarterly reports for each company.
    2. Convert PDFs to JSON.
    3. Extract metrics.
    4. Append new rows to dataset.csv.
    """

    logger.info("=" * 90)
    logger.info("🚀 Starting Full ETL Pipeline")
    logger.info("=" * 90)

    # Load existing dataset (for incremental updates)
    existing_df = load_and_prepare_data(DATA_FILE_PATH)
    all_new_records: List[pd.Series] = []

    for symbol in COMPANIES:
        logger.info(f"Processing company: {symbol}")

        # Step 1: Scrape reports
        pdf_paths = web_scrapper.main(symbol)
        if not pdf_paths:
            logger.warning(f"No PDFs downloaded for {symbol}. Skipping.")
            continue

        # Step 2: Convert PDFs → JSON
        json_paths = []
        for pdf_path in pdf_paths:
            try:
                output_jsons = table_converter.main(pdf_path, TABLES_FOLDER)
                if not output_jsons:
                    logger.warning(f"No JSON files generated for {pdf_path}. Skipping.")
                    continue

                json_paths.extend(output_jsons)
            except Exception as e:
                logger.error(f"Error processing {pdf_path}: {e}")
                continue

        # Step 3: Extract metrics
        for json_file in json_paths:
            try:
                metrics_row = metrics_builder.main(json_file, symbol)
                if metrics_row is None:
                    continue

                all_new_records.append(metrics_row)
                logger.info(f"✅ Added new metrics for {symbol} ({period})")

            except Exception as e:
                logger.error(f"Error processing {json_file}: {e}")

    # Step 4: Merge and save
    if not all_new_records:
        logger.info("No new metrics extracted. Nothing to update.")
        return existing_df

    new_df = pd.DataFrame(all_new_records)
    logger.info(f"Extracted {len(new_df)} new metric rows.")

    if not existing_df.empty:
        combined = pd.concat([existing_df, new_df], ignore_index=True)
        combined.drop_duplicates(subset=["Company", "Period"], keep="last", inplace=True)
    else:
        combined = new_df

    combined = combined.sort_values(by=["Company", "Period"]).reset_index(drop=True)
    combined.to_csv(DATA_FILE_PATH, index=False)

    logger.info(f"✅ Dataset updated successfully → {DATA_FILE_PATH}")
    logger.info("ETL pipeline completed successfully ✅")

    return combined


if __name__ == "__main__":
    updated_df = run_extraction_pipeline()
    print("Pipeline completed.")
    if updated_df is not None:
        print(f"Final dataset shape: {updated_df.shape}")
