import pdfplumber
import pandas as pd
import numpy as np
import os
import json
import logging
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Tuple, Optional, Dict, Any

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Constants for PDF Processing Tolerances and Parameters ---

# Tolerance factor for vertical proximity when grouping words into lines.
# Multiplied by the average height of two adjacent words.
LINE_GROUPING_TOLERANCE_FACTOR = 0.3 

# Gap threshold factor for merging adjacent words in a line.
# Multiplied by the average word height in the line.
WORD_MERGE_GAP_FACTOR = 0.6

# Gap tolerance factor for detecting numeric columns.
# Multiplied by the median word width.
NUMERIC_COLUMN_GAP_FACTOR = 0.5

# Minimum number of numeric rows required to keep a detected numeric column.
MIN_NUMERIC_ROWS_PER_COLUMN = 3

# Fraction of page height considered 'top' for title/subtitle detection.
TITLE_SUBTITLE_TOP_FRACTION = 0.2

# Maximum distance (in PDF units) for a word's center to be assigned to the nearest column.
COLUMN_ASSIGNMENT_THRESHOLD = 15

# Tolerance (in PDF units) for y-center to group words into the same table row.
TABLE_ROW_Y_TOLERANCE = 5

# --- Helper Functions ---

def is_numeric_word(word: str) -> bool:
    """Return True if the word is numeric (contains no alphabetic characters)."""
    return not any(char.isalpha() for char in word)

def compute_geometry(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute geometric and textual features for pdfplumber word boxes.
    Adds 'width', 'height', 'x_center', 'y_center', and 'is_numeric' columns.
    """
    df["width"] = df["x1"] - df["x0"]
    df["height"] = df["bottom"] - df["top"]
    df["x_center"] = (df["x0"] + df["x1"]) / 2
    df["y_center"] = (df["top"] + df["bottom"]) / 2
    df["is_numeric"] = df["text"].apply(is_numeric_word)
    logger.debug("Geometric features computed.")
    return df

# --- Core PDF Structure Extraction Functions ---

def group_words_into_lines(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group all words into lines based on vertical proximity.

    Words are considered part of the same line if the absolute difference
    between their 'y_center' is less than a tolerance based on their average height.
    """
    df = df.sort_values(by=["y_center", "x0"]).reset_index(drop=True)
    line_groups: List[pd.Series] = []
    line_id = 0

    if df.empty:
        return pd.DataFrame()

    current_line: List[pd.Series] = [df.iloc[0].copy()]
    current_y = df.iloc[0]["y_center"]
    current_height = df.iloc[0]["height"]

    for _, row in df.iloc[1:].iterrows():
        # Tolerance is a fraction of the average height
        tolerance = LINE_GROUPING_TOLERANCE_FACTOR * ((current_height + row["height"]) / 2)
        
        if abs(row["y_center"] - current_y) <= tolerance:
            current_line.append(row.copy())
            # Update current_y and current_height based on the running line average
            current_y = np.mean([w["y_center"] for w in current_line])
            current_height = np.mean([w["height"] for w in current_line])
        else:
            # Finalize the current line
            for word in current_line:
                word["line_id"] = line_id
                line_groups.append(word)
            line_id += 1
            # Start a new line
            current_line = [row.copy()]
            current_y = row["y_center"]
            current_height = row["height"]

    # Add the last line
    for word in current_line:
        word["line_id"] = line_id
        line_groups.append(word)

    logger.debug(f"Grouped words into {line_id + 1} lines.")
    return pd.DataFrame(line_groups)

def merge_words_in_lines(lines_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge adjacent words in each line into longer text blocks based on horizontal gap.

    Words are merged if the gap between them is less than a threshold
    (based on word height) and they are not two numeric blocks separated by a small gap.
    """
    merged_lines: List[pd.Series] = []

    for _, group in lines_df.groupby("line_id"):
        group = group.sort_values("x0").reset_index(drop=True)
        avg_height = group["height"].mean()
        gap_threshold = avg_height * WORD_MERGE_GAP_FACTOR

        current = group.iloc[0].copy()
        for _, next_word in group.iloc[1:].iterrows():
            gap = next_word["x0"] - current["x1"]
            
            if gap <= gap_threshold:
                # Prevent merging two numeric blocks if the gap is still large relative to height
                should_merge = not (current["is_numeric"] and next_word["is_numeric"] and gap > gap_threshold)
                
                if should_merge:
                    # Merge text and update block boundaries/properties
                    current["text"] += " " + next_word["text"]
                    current["x1"] = next_word["x1"]
                    current["bottom"] = max(current["bottom"], next_word["bottom"])
                    current["top"] = min(current["top"], next_word["top"])
                    current["is_numeric"] = current["is_numeric"] and next_word["is_numeric"]
                else:
                    # Don't merge (e.g., small numeric columns)
                    merged_lines.append(current)
                    current = next_word.copy()
            else:
                # Gap too large, finalize current block and start a new one
                merged_lines.append(current)
                current = next_word.copy()

        merged_lines.append(current)

    logger.debug(f"Merged words into {len(merged_lines)} blocks.")
    return pd.DataFrame(merged_lines).reset_index(drop=True)

# --- Column Detection Functions ---

def detect_numeric_columns(merged_df: pd.DataFrame) -> List[Tuple[float, float]]:
    """
    Detect numeric column x-boundaries from merged numeric blocks.

    Blocks are grouped based on horizontal proximity (using a gap tolerance)
    and then overlapping groups are merged.
    """
    numeric_blocks = merged_df[merged_df["is_numeric"]].copy()
    numeric_columns: List[Tuple[float, float]] = []

    if numeric_blocks.empty:
        logger.debug("No numeric blocks found for column detection.")
        return []

    numeric_blocks = numeric_blocks.sort_values("x0").reset_index(drop=True)
    
    # Gap tolerance based on median word width
    median_width = merged_df["width"].median() if not merged_df.empty else 10
    gap_tolerance = median_width * NUMERIC_COLUMN_GAP_FACTOR

    # Initial grouping of numeric blocks
    current_x0, current_x1 = numeric_blocks.iloc[0]["x0"], numeric_blocks.iloc[0]["x1"]

    for _, row in numeric_blocks.iloc[1:].iterrows():
        if row["x0"] - current_x1 <= gap_tolerance:
            current_x1 = max(current_x1, row["x1"])
        else:
            numeric_columns.append((current_x0, current_x1))
            current_x0, current_x1 = row["x0"], row["x1"]
    numeric_columns.append((current_x0, current_x1))

    # Merge overlapping or adjacent columns
    merged_cols: List[Tuple[float, float]] = []
    for x0, x1 in numeric_columns:
        if not merged_cols:
            merged_cols.append((x0, x1))
        else:
            prev_x0, prev_x1 = merged_cols[-1]
            # Check for overlap or adjacency within tolerance
            if x0 - prev_x1 <= gap_tolerance:
                merged_cols[-1] = (prev_x0, max(prev_x1, x1))
            else:
                merged_cols.append((x0, x1))

    logger.debug(f"Initial numeric column detection found {len(merged_cols)} columns.")
    return merged_cols

def remove_numeric_column_outliers(merged_df: pd.DataFrame, numeric_columns: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """
    Remove numeric columns that have fewer than MIN_NUMERIC_ROWS_PER_COLUMN numeric entries.
    """
    filtered_numeric_columns: List[Tuple[float, float]] = []
    
    for x0, x1 in numeric_columns:
        # Count numeric rows whose x_center falls inside this column's x-range
        numeric_rows = merged_df[
            merged_df["is_numeric"] &
            (merged_df["x_center"] >= x0) &
            (merged_df["x_center"] <= x1)
        ]
        
        if len(numeric_rows) >= MIN_NUMERIC_ROWS_PER_COLUMN:
            filtered_numeric_columns.append((x0, x1))
        else:
            logger.info(f"Removed numeric column {x0:.1f}-{x1:.1f} with only {len(numeric_rows)} values (min required: {MIN_NUMERIC_ROWS_PER_COLUMN}).")
    
    return filtered_numeric_columns

def detect_intermediate_text_column(merged_df: pd.DataFrame, numeric_columns: List[Tuple[float, float]]) -> Tuple[Optional[Tuple[float, float]], List[pd.Series]]:
    """
    Detects the primary text column by finding non-numeric blocks that do not 
    horizontally overlap with any detected numeric column.
    Chooses the column with the most rows.
    """
    text_blocks = merged_df[~merged_df["is_numeric"]].copy()
    if text_blocks.empty:
        logger.warning("No text blocks detected for text column identification.")
        return None, []

    # Filter out text blocks that overlap ANY numeric column
    safe_blocks: List[pd.Series] = []
    for _, row in text_blocks.iterrows():
        # Overlap condition: not (A's end is before B's start OR A's start is after B's end)
        overlaps = any(
            not (row["x1"] <= x0 or row["x0"] >= x1)
            for x0, x1 in numeric_columns
        )
        if not overlaps:
            safe_blocks.append(row)
            
    if not safe_blocks:
        logger.warning("All text blocks overlap numeric columns. No safe text column detected.")
        return None, []

    safe_blocks_df = pd.DataFrame(safe_blocks)
    
    # Group safe text blocks horizontally into columns
    safe_blocks_df = safe_blocks_df.sort_values(["x_center", "y_center"])
    candidate_columns: List[List[pd.Series]] = []

    current_col: List[pd.Series] = [safe_blocks_df.iloc[0]]
    current_x = safe_blocks_df.iloc[0]["x_center"]
    
    # Tolerance for text column grouping (using 1.0 * median width)
    median_width = merged_df["width"].median() if not merged_df.empty else 10
    tolerance = median_width * 1.0

    for _, row in safe_blocks_df.iloc[1:].iterrows():
        if abs(row["x_center"] - current_x) <= tolerance:
            current_col.append(row)
            # Update running average x_center
            current_x = np.mean([w["x_center"] for w in current_col])
        else:
            candidate_columns.append(current_col)
            current_col = [row]
            current_x = row["x_center"]
    candidate_columns.append(current_col)

    # Pick the column with the most text rows
    candidate_columns.sort(key=lambda c: len(c), reverse=True)
    selected_column = candidate_columns[0]

    x0 = min([w["x0"] for w in selected_column])
    x1 = max([w["x1"] for w in selected_column])

    logger.info(f"Detected safe text column (non-overlapping): x={x0:.1f} to x={x1:.1f}, {len(selected_column)} rows.")

    return (x0, x1), selected_column

# --- Table Construction Functions ---

def assign_words_to_columns(merged_df: pd.DataFrame, numeric_columns: List[Tuple[float, float]], 
                            text_column: Optional[Tuple[float, float]]) -> pd.DataFrame:
    """
    Assign each word block to a column index based on its x_center.
    Column 0 = text column, Column 1+ = numeric columns (left-to-right).
    Words slightly outside a column boundary (within COLUMN_ASSIGNMENT_THRESHOLD) 
    are assigned to the nearest column.
    """
    word_cols: List[Tuple[str, int, float]] = []

    all_columns: List[Tuple[int, Tuple[float, float]]] = []
    if text_column:
        # Text column is index 0
        all_columns.append((0, text_column))
    
    # Numeric columns are indices 1, 2, 3...
    all_columns += [(i + 1, x) for i, x in enumerate(numeric_columns)]

    for _, row in merged_df.iterrows():
        x_center = row["x_center"]
        assigned = False

        # 1. Check exact column ranges
        for col_idx, (x0, x1) in all_columns:
            if x_center >= x0 and x_center <= x1:
                word_cols.append((row["text"], col_idx, row["y_center"]))
                assigned = True
                break

        # 2. If not assigned, check threshold (nearest column)
        if not assigned:
            nearest_col = None
            min_dist = float("inf")
            for col_idx, (x0, x1) in all_columns:
                # Distance to the nearest column edge
                dist = min(abs(x_center - x0), abs(x_center - x1))
                if dist < min_dist and dist <= COLUMN_ASSIGNMENT_THRESHOLD:
                    min_dist = dist
                    nearest_col = col_idx
            
            if nearest_col is not None:
                word_cols.append((row["text"], nearest_col, row["y_center"]))
                assigned = True

        # 3. Ignore words completely outside threshold
        if not assigned:
            logger.debug(f"Ignoring word block: '{row['text']}' at x_center {x_center:.1f}")
            continue

    logger.debug(f"Assigned {len(word_cols)} word blocks to columns.")
    return pd.DataFrame(word_cols, columns=["text", "col", "y_center"])

def build_table_from_columns(word_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a structured table (DataFrame) from words assigned to columns.
    Words with y_center within TABLE_ROW_Y_TOLERANCE are grouped into the same row.
    """
    if word_df.empty:
        return pd.DataFrame()
        
    word_df = word_df.sort_values("y_center").reset_index(drop=True)
    rows: List[List[pd.Series]] = []
    current_row: List[pd.Series] = []
    current_y = word_df.iloc[0]["y_center"]
    
    for _, row in word_df.iterrows():
        if abs(row["y_center"] - current_y) <= TABLE_ROW_Y_TOLERANCE:
            current_row.append(row)
        else:
            rows.append(current_row)
            current_row = [row]
            current_y = row["y_center"]
    rows.append(current_row) # Add the last row

    # Convert row blocks into structured row dictionaries
    table_rows: List[Dict[int, str]] = []
    for row_blocks in rows:
        row_dict: Dict[int, str] = {}
        for block in row_blocks:
            col = block["col"]
            text = block["text"]
            # Concatenate blocks in the same column/row horizontally
            if col in row_dict:
                row_dict[col] += " " + text
            else:
                row_dict[col] = text
        table_rows.append(row_dict)
    
    # Convert to DataFrame, ensuring all columns (0 to max_col) exist
    max_col = word_df["col"].max() if not word_df.empty else 0
    table_df = pd.DataFrame(table_rows, columns=range(max_col + 1))
    
    logger.debug(f"Built initial table with {len(table_df)} rows and {table_df.shape[1]} columns.")
    return table_df

# --- Title and Subtitle Detection Functions ---

def detect_title_subtitle_from_merged(merged_df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    """
    Detects the main title and optional subtitle from the tallest word blocks
    in the top region (TITLE_SUBTITLE_TOP_FRACTION) of the page.
    """
    if merged_df.empty:
        return None, None

    # Recalculate if columns were not added/present
    if "y_center" not in merged_df.columns:
        merged_df["y_center"] = (merged_df["top"] + merged_df["bottom"]) / 2
    if "height" not in merged_df.columns:
        merged_df["height"] = merged_df["bottom"] - merged_df["top"]

    page_height = merged_df["bottom"].max()
    top_limit = TITLE_SUBTITLE_TOP_FRACTION * page_height

    # Lines in top region
    top_lines = merged_df[merged_df["y_center"] <= top_limit].copy()
    if top_lines.empty:
        return None, None

    # Sort by height descending to find the tallest (likely title)
    top_lines_sorted = top_lines.sort_values("height", ascending=False).reset_index(drop=True)

    title = top_lines_sorted.iloc[0]["text"]
    subtitle = None

    if len(top_lines_sorted) > 1:
        # Check the second tallest block
        title_y = top_lines_sorted.iloc[0]["y_center"]
        candidates = top_lines_sorted.iloc[1:]
        subtitle_row = candidates.sort_values("height", ascending=False).iloc[0]
        
        # Subtitle must be vertically below the title to avoid picking a large header
        if subtitle_row["y_center"] > title_y:
            subtitle = subtitle_row["text"]
            
    logger.debug(f"Detected title: '{title}', subtitle: '{subtitle}'")
    return title, subtitle

def filter_rows_below_title(merged_df: pd.DataFrame, title_text: Optional[str], subtitle_text: Optional[str] = None) -> pd.DataFrame:
    """
    Filters the merged blocks to keep only those starting below the title and/or subtitle.
    The filtering point (y_cut) is the maximum bottom coordinate of the title/subtitle rows.
    """
    df = merged_df.copy()
    if "y_center" not in df.columns:
        df["y_center"] = (df["top"] + df["bottom"]) / 2

    y_cut = 0.0
    
    # 1. Title Cutoff
    if title_text:
        title_row = df[df["text"] == title_text]
        if not title_row.empty:
            y_cut = title_row["bottom"].max()
            logger.debug(f"Title '{title_text}' found, setting initial y_cut={y_cut:.1f}")

    # 2. Subtitle Cutoff (if present and lower)
    if subtitle_text:
        subtitle_row = df[df["text"] == subtitle_text]
        if not subtitle_row.empty:
            y_cut = max(y_cut, subtitle_row["bottom"].max())
            logger.debug(f"Subtitle '{subtitle_text}' found, final y_cut={y_cut:.1f}")

    # Filter rows whose y_center is strictly below the cutoff line
    if y_cut > 0:
        filtered_df = df[df["y_center"] > y_cut].copy().reset_index(drop=True)
    else:
        filtered_df = df.copy().reset_index(drop=True)
        
    logger.debug(f"Filtered {len(df)} rows down to {len(filtered_df)} rows below title/subtitle cutoff.")
    return filtered_df

# --- Post-processing and Merging Functions ---

def merge_rows(table_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge adjacent rows based on content patterns:
      1. Text-only row followed by any row: merge text downwards (line break).
      2. Number-only row followed by number-only row: merge all columns as strings downwards.

    No summing; all merged values become strings.
    """
    if table_df.empty:
        return pd.DataFrame()
        
    table_df = table_df.copy()
    
    # Text column is always column 0
    text_col_index = 0
    numeric_col_indices = list(range(1, table_df.shape[1]))
    
    i = 0
    while i < len(table_df) - 1:
        row = table_df.iloc[i]
        next_row = table_df.iloc[i + 1]

        row_text = "" if pd.isna(row[text_col_index]) else str(row[text_col_index]).strip()
        numeric_empty = row[numeric_col_indices].isna().all()
        numeric_filled = not numeric_empty

        next_text = "" if pd.isna(next_row[text_col_index]) else str(next_row[text_col_index]).strip()
        next_numeric_empty = next_row[numeric_col_indices].isna().all()
        next_numeric_filled = not next_numeric_empty

        merged = False
        
        # Rule 1: Text-only row (often a continuation/sub-heading) → merge text down
        if row_text != "" and numeric_empty:
            new_text = (row_text + " " + next_text).strip()
            table_df.iat[i + 1, text_col_index] = new_text
            table_df.drop(index=i, inplace=True)
            table_df.reset_index(drop=True, inplace=True)
            merged = True
            logger.debug(f"Merged text-only row {i} into row {i+1} (Text merge).")

        # Rule 2: Number-only row followed by another number-only row (often multi-line numeric data)
        elif row_text == "" and numeric_filled and next_text == "" and next_numeric_filled:
            for col in range(table_df.shape[1]):
                val1 = "" if pd.isna(row[col]) else str(row[col]).strip()
                val2 = "" if pd.isna(next_row[col]) else str(next_row[col]).strip()
                
                if val1 != "" and val2 != "":
                    # Combine non-empty strings with a space
                    table_df.iat[i + 1, col] = val1 + " " + val2
                elif val1 != "":
                    # Carry forward val1 if val2 is empty
                    table_df.iat[i + 1, col] = val1
                # If val1 is empty, keep val2 (which might be empty or filled)
            
            table_df.drop(index=i, inplace=True)
            table_df.reset_index(drop=True, inplace=True)
            merged = True
            logger.debug(f"Merged number-only row {i} into row {i+1} (Numeric stack merge).")
        
        if not merged:
            i += 1

    logger.info(f"Final table size after row merging: {len(table_df)} rows.")
    return table_df

# --- Parallel Processing Functions ---

def process_single_page(args: Tuple[int, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """
    Orchestrates the extraction and structuring process for a single PDF page.
    Designed for use with ProcessPoolExecutor.
    """
    page_number, words = args
    page_idx = page_number + 1
    
    logger.info(f"Starting processing for page {page_idx}...")
    
    result: Dict[str, Any] = {
        "page_number": page_number,
        "title": None,
        "subtitle": None,
        "table_df": pd.DataFrame(),
        "numeric_columns": [],
        "text_column": None,
        "merged_df": pd.DataFrame()
    }
    
    try:
        if not words:
            logger.warning(f"Page {page_idx} contains no words.")
            return result

        # 1. Initial Processing
        df = compute_geometry(pd.DataFrame(words))
        if df.empty:
            raise ValueError("No valid word boxes extracted after geometry computation.")

        lines_df = group_words_into_lines(df)
        merged_df = merge_words_in_lines(lines_df)
        
        # 2. Column Detection
        numeric_columns = detect_numeric_columns(merged_df)
        numeric_columns_clean = remove_numeric_column_outliers(merged_df, numeric_columns)
        text_column, _ = detect_intermediate_text_column(merged_df, numeric_columns_clean)
        
        # 3. Title/Subtitle and Filtering
        title, subtitle = detect_title_subtitle_from_merged(merged_df)
        filtered_df = filter_rows_below_title(merged_df, title, subtitle)
        
        # 4. Table Construction
        word_column_df = assign_words_to_columns(filtered_df, numeric_columns_clean, text_column)
        table_df = build_table_from_columns(word_column_df)
        
        # 5. Post-processing Row Merging
        final_table_df = merge_rows(table_df)

        result.update({
            "title": title,
            "subtitle": subtitle,
            "table_df": final_table_df,
            "numeric_columns": numeric_columns_clean,
            "text_column": text_column,
            "merged_df": merged_df
        })
        logger.info(f"Successfully processed page {page_idx}.")
        return result

    except Exception as e:
        logger.error(f"Error processing page {page_idx}: {e}", exc_info=True)
        result["error"] = str(e)
        return result

def main(pdf_path: str, output_folder: str, max_workers: Optional[int] = None, batch: bool = False) -> List[str]:
    """
    Process one or multiple PDF files and return a list of generated JSON file paths.
    
    Args:
        pdf_path: Path to a PDF file or a directory containing PDFs.
        output_folder: Folder to save the resulting JSON file(s).
        max_workers: Number of parallel workers for page processing.
        batch: If True, treat pdf_path as a directory and process all PDFs inside.
    
    Returns:
        List[str]: A list of full paths to created JSON files.
    """
    created_json_files: List[str] = []

    if batch:
        if not os.path.isdir(pdf_path):
            logger.error(f"Batch mode specified, but '{pdf_path}' is not a directory.")
            return created_json_files
        
        logger.info(f"Starting batch processing for folder: {pdf_path}")
        for file_name in os.listdir(pdf_path):
            if file_name.lower().endswith(".pdf"):
                file_path = os.path.join(pdf_path, file_name)
                try:
                    json_path = main(file_path, output_folder, max_workers=max_workers, batch=False)
                    created_json_files.extend(json_path)  # json_path itself is a list
                except Exception as e:
                    logger.error(f"Skipping file {file_name} due to error: {e}")
        logger.info(f"Batch processing complete. Generated {len(created_json_files)} JSON files.")
        return created_json_files

    # --- Single PDF Mode ---
    pdf_name = os.path.basename(pdf_path)
    json_name = os.path.splitext(pdf_name)[0] + ".json"
    json_path = os.path.join(output_folder, json_name)

    logger.info(f"Starting PDF processing for: {pdf_path}")
    pages_data: List[Dict[str, Any]] = []

    try:
        with pdfplumber.open(pdf_path) as pdf:
            tasks = [(i, pdf.pages[i].extract_words()) for i in range(len(pdf.pages))]
            num_pages = len(pdf.pages)
        
        logger.info(f"PDF contains {num_pages} pages. Running with max_workers={max_workers or os.cpu_count()}.")

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            future_to_page = {executor.submit(process_single_page, task): task[0] for task in tasks}
            for future in as_completed(future_to_page):
                page_result = future.result()
                pages_data.append(page_result)
                logger.info(f"Page {page_result['page_number'] + 1}/{num_pages} completed.")

        # Sort pages back into original order
        pages_data.sort(key=lambda x: x['page_number'])

        # Convert DataFrames to JSON-friendly dicts
        for page in pages_data:
            if 'merged_df' in page and isinstance(page['merged_df'], pd.DataFrame):
                page['merged_df'] = page['merged_df'].to_dict(orient='records')
            if 'table_df' in page and isinstance(page['table_df'], pd.DataFrame):
                page['table_df'] = page['table_df'].replace({np.nan: None}).to_dict(orient='records')

        # Save JSON
        os.makedirs(output_folder, exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(pages_data, f, ensure_ascii=False, indent=2)

        logger.info(f"Successfully saved structured data to: {json_path}")
        created_json_files.append(json_path)
        return created_json_files

    except FileNotFoundError:
        logger.error(f"PDF file not found at: {pdf_path}")
        raise
    except Exception as e:
        logger.critical(f"A critical error occurred during main execution: {e}", exc_info=True)
        raise

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process PDF(s) and extract structured table data to JSON.")
    parser.add_argument("pdf_file", help="Path to a PDF file or a directory containing PDFs.")
    parser.add_argument("output_folder", help="Folder to save the resulting JSON file(s).")
    parser.add_argument("--workers", type=int, default=None, help="Number of parallel workers (defaults to CPU cores).")
    parser.add_argument("--batch", action="store_true", help="Treat 'pdf_file' argument as a folder containing PDF files for batch processing.")

    args = parser.parse_args()

    try:
        created_files = main(args.pdf_file, args.output_folder, max_workers=args.workers, batch=args.batch)
        print(json.dumps(created_files, indent=2))
    except Exception as e:
        logger.error(f"Failed to process file(s): {e}")
