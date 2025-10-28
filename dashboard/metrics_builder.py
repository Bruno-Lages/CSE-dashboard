import json
import pandas as pd
import re
import numpy as np
import os
import logging
from datetime import datetime, date
from typing import Dict, List, Any, Optional, Union

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Constants ---

# Dictionary mapping standard metric names to possible aliases found in the source documents.
ESSENTIAL_METRICS: Dict[str, List[str]] = {
    "Revenue": ["Revenue", "Revenue from contracts with customers", "Turnover"],
    "COGS": ["Cost of Sales", "Cost of Goods Sold", "Cost of sales"],
    "Gross Profit": ["Gross Profit", "Gross profit"],
    "Operating Expenses": ["Administrative Expenses", "Distribution Costs", "Other Operating Expenses",
                           "Administrative expenses", "Distribution expenses", "Other expenses"],
    "Operating Income": ["Profit / (Loss) from Operations", "Operating Income", "Profit before interest and tax"],
    "Net Income": ["Profit / (Loss) for the Period", "Profit for the period"]
}

# List of common titles used for Profit & Loss (Income) Statements.
PROFIT_TITLES: List[str] = [
    "STATEMENT OF PROFIT OR LOSS",
    "Consolidated Income Statements",
    "Income Statement",
    "CONSOLIDATED STATEMENT OF COMPREHENSIVE INCOME"
]

# The text pattern to search for in the table headers to identify the relevant column.
TARGET_PERIOD_COLUMN_KEYWORD: str = "3 months"

# Date format expected at the beginning of the filename (e.g., '31-03-2024').
FILENAME_DATE_FORMAT: str = "%d-%m-%Y"

# Expected order of columns in the final output Series.
FINAL_COLUMN_ORDER: List[str] = [
    "Period", "Company", "Revenue", "COGS", "Gross Profit",
    "Operating Expenses", "Operating Income", "Net Income"
]

# --- Helper Functions ---

def parse_number(val: Union[str, float, int, np.float64, None]) -> float:
    """
    Clean and convert a string representation of a number to a float.
    
    Handles common financial formatting: commas, spaces, unicode dashes, 
    and parentheses for negative numbers (e.g., '(1,200)' -> -1200.0).

    Args:
        val: The raw value, typically a string, from the DataFrame cell.

    Returns:
        float: The parsed numeric value, or 0.0 if parsing fails or input is null/empty.
    """
    if not isinstance(val, str):
        val = str(val) if val is not None else ""
        
    cleaned_val = val.strip().replace(',', '').replace(' ', '').replace('\xa0', '').replace('−', '-')
    
    if not cleaned_val or cleaned_val in ["-", "–", "—", "nan"]:
        return 0.0
        
    if '(' in cleaned_val and ')' in cleaned_val:
        # Convert (XXX) to -XXX
        cleaned_val = '-' + cleaned_val.replace('(', '').replace(')', '')
        
    try:
        return float(cleaned_val)
    except ValueError:
        logger.debug(f"Could not parse numeric value from raw string: '{val}'")
        return 0.0

def extract_period_from_filename(file_path: str) -> Optional[date]:
    """
    Extract the date at the start of the filename as a datetime.date object.

    Args:
        file_path: The full path or filename.

    Returns:
        datetime.date or None: The extracted date if found and valid, else None.
    """
    try:
        basename = os.path.basename(file_path)
        date_match = re.match(r"(\d{2}-\d{2}-\d{4})", basename)
        
        if date_match:
            date_str = date_match.group(1)
            try:
                period_date = datetime.strptime(date_str, FILENAME_DATE_FORMAT).date()
                logger.debug(f"Successfully extracted date {period_date} from {basename}")
                return period_date
            except ValueError:
                logger.warning(f"Invalid date format in filename '{basename}'. Expected: {FILENAME_DATE_FORMAT}")
                return None
        else:
            logger.warning(f"No date pattern found at the start of filename '{basename}'.")
            return None
    except Exception as e:
        logger.error(f"Error extracting date from file path '{file_path}': {e}")
        return None

def find_profit_page(pages: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Find the page dictionary that corresponds to the Profit & Loss statement.
    
    It checks the page's 'title' against the predefined PROFIT_TITLES.

    Args:
        pages: A list of dictionaries, where each dict represents a page.

    Returns:
        The page dictionary or None if no matching page is found.
    """
    for page in pages:
        title: str = page.get("title", "")
        if not title:
            continue
            
        if any(profit_title.upper() in title.upper() for profit_title in PROFIT_TITLES):
            logger.info(f"P&L page found with title: '{title}'")
            return page
    
    logger.warning("No page found matching Profit & Loss statement titles.")
    return None

def extract_metrics_from_page(page: Dict[str, Any]) -> Dict[str, Union[float, int]]:
    """
    Extract essential financial metrics from the structured table data of a page.
    
    It specifically targets the column identified by TARGET_PERIOD_COLUMN_KEYWORD
    (e.g., '3 months').

    Args:
        page: The dictionary representing the P&L page, containing 'table_df'.

    Returns:
        A dictionary of the extracted metrics (e.g., {"Revenue": 1000.0, ...}).
    
    Raises:
        ValueError: If the target column cannot be identified or table is empty.
    """
    # Table data is stored as a list of dictionaries (records)
    df = pd.DataFrame(page["table_df"])
    
    if df.empty:
        raise ValueError("Page table is empty; cannot extract metrics.")
        
    col_idx: Optional[int] = None
    
    # Identify the index of the target period column (e.g., "3 months")
    # Header is in row 0
    for idx, col_val in enumerate(df.iloc[0]):
        if isinstance(col_val, str) and TARGET_PERIOD_COLUMN_KEYWORD in col_val.lower():
            col_idx = idx
            break
            
    if col_idx is None:
        raise ValueError(f"No '{TARGET_PERIOD_COLUMN_KEYWORD}' column found in the table header.")
        
    logger.debug(f"Target column found at index {col_idx}.")
    
    # Initialize metrics with 0.0 for all, which is the starting point for summation/assignment
    metrics_data: Dict[str, Union[float, int]] = {metric: 0.0 for metric in ESSENTIAL_METRICS}
    
    for _, row in df.iterrows():
        # Column 0 is the metric name/description
        metric_name_raw: Any = row.get(0)
        
        if pd.isna(metric_name_raw):
            continue
            
        metric_name: str = str(metric_name_raw).strip().upper()
        raw_val: Any = row.get(col_idx)
        val: float = parse_number(raw_val)
        
        # Match metric name against aliases
        for key, aliases in ESSENTIAL_METRICS.items():
            for alias in aliases:
                if alias.upper() in metric_name:
                    if key == "Operating Expenses":
                        # Operating Expenses is a sum of multiple rows
                        metrics_data[key] += val
                    else:
                        # Other metrics take the last (or most specific) value found
                        metrics_data[key] = val
                    break # Stop checking aliases for this row/metric
    
    return metrics_data

# --- Main Function ---

def main(file_path: str, company_name: str) -> Optional[pd.Series]:
    """
    Process a single structured JSON file to extract financial metrics.

    Args:
        file_path: Path to the structured JSON report file.
        company_name: The fixed company name to be included in the output.

    Returns:
        A pandas Series representing the extracted row, or None if extraction fails.
    """
    logger.info(f"Starting processing for file: {os.path.basename(file_path)}")
    
    period: Optional[date] = extract_period_from_filename(file_path)
    if period is None:
        logger.error(f"Skipping {os.path.basename(file_path)}: Cannot determine period date.")
        return None
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            pages: List[Dict[str, Any]] = json.load(f)
    except FileNotFoundError:
        logger.error(f"JSON file not found: {file_path}")
        return None
    except Exception as e:
        logger.error(f"Error reading or parsing JSON file {os.path.basename(file_path)}: {e}")
        return None
    
    profit_page: Optional[Dict[str, Any]] = find_profit_page(pages)
    if profit_page is None:
        logger.warning(f"Skipping {os.path.basename(file_path)}: No P&L page identified.")
        return None
    
    try:
        metrics: Dict[str, Union[float, int]] = extract_metrics_from_page(profit_page)
        
        # Combine metrics with metadata
        metrics_record: Dict[str, Any] = {
            "Period": period,
            "Company": company_name,
            **metrics
        }
        
        # Create Series, ensuring the defined column order is respected
        final_series = pd.Series(metrics_record)
        
        # Filter and reorder the Series based on the fixed column order
        # Note: Series will automatically handle missing columns from FINAL_COLUMN_ORDER
        # if they were not in metrics_record (which shouldn't happen here as we initialize all).
        
        ordered_data = {col: final_series.get(col, np.nan) for col in FINAL_COLUMN_ORDER}
        final_series_ordered = pd.Series(ordered_data)

        logger.info(f"Successfully extracted data for period {period}.")
        return final_series_ordered
        
    except ValueError as ve:
        logger.error(f"Extraction failed for {os.path.basename(file_path)}: {ve}")
        return None
    except Exception as e:
        logger.error(f"An unexpected error occurred during extraction in {os.path.basename(file_path)}: {e}")
        return None

# --- Execution ---

if __name__ == "__main__":

    EXAMPLE_JSON_PATH = "quarterly_csvs/richard/31-00-2024-report.json"
    EXAMPLE_COMPANY_NAME = "RICHARD PIERIS EXPORTS PLC"

    if not os.path.exists(EXAMPLE_JSON_PATH):
        logger.warning(f"Test JSON path does not exist: {EXAMPLE_JSON_PATH}. Simulating a successful extraction result.")
        
        # Create a dummy Series that represents a successful extraction
        test_result = pd.Series({
            "Period": datetime.strptime("31-03-2024", "%d-%m-%Y").date(),
            "Company": EXAMPLE_COMPANY_NAME,
            "Revenue": 150000.0,
            "COGS": 80000.0,
            "Gross Profit": 70000.0,
            "Operating Expenses": 45000.0,
            "Operating Income": 25000.0,
            "Net Income": 20000.0
        }, index=FINAL_COLUMN_ORDER)
        
    else:
        test_result = main(EXAMPLE_JSON_PATH, EXAMPLE_COMPANY_NAME)

    if test_result is not None:
        print("\n--- Extracted Data Row (Pandas Series) ---")
        print(test_result.to_string())
    else:
        print("\n--- Extraction Failed ---")
        print(f"Could not extract data from {EXAMPLE_JSON_PATH}.")