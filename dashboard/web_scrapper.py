import os
import re
import time
import logging
import requests
import argparse
from multiprocessing import Pool, cpu_count
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

# ==========================
# Configuration
# ==========================
DOWNLOAD_DIR = "docs"
BASE_URL = "https://www.cse.lk/pages/company-profile/company-profile.component.html?symbol={symbol}"

SELENIUM_TIMEOUT = 30
WINDOW_SIZE = "1920,1080"
HEADLESS = True

REQUEST_TIMEOUT = 30
BATCH_SIZE = 4

DATE_REGEX = re.compile(r"(\d{1,2}\s*[\/\-.]\s*\d{1,2}\s*[\/\-.]\s*\d{2,4})")

# ==========================
# Logging Configuration
# ==========================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ==========================
# Helper Functions
# ==========================
def setup_driver() -> webdriver.Chrome:
    """Set up and return a Selenium Chrome driver."""
    options = Options()
    if HEADLESS:
        options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument(f"--window-size={WINDOW_SIZE}")
    driver = webdriver.Chrome(options=options)
    return driver


def wait_for_table(driver: webdriver.Chrome) -> None:
    """Wait until the quarterly reports table is fully loaded."""
    wait = WebDriverWait(driver, SELENIUM_TIMEOUT)

    # Click Financials
    financials_link = wait.until(
        EC.element_to_be_clickable((By.XPATH, "//a[contains(., 'Financials')]"))
    )
    financials_link.click()

    # Click Quarterly Reports
    quarterly_link = wait.until(
        EC.element_to_be_clickable((By.XPATH, "//a[contains(., 'Quarterly Reports')]"))
    )
    quarterly_link.click()

    # Wait for table to appear and have text
    wait.until(EC.presence_of_element_located(
        (By.CSS_SELECTOR, "div.tab-pane.active table.data-table")
    ))

    def table_has_text(driver_):
        rows = driver_.find_elements(By.CSS_SELECTOR,
                                     "div.tab-pane.active table.data-table tbody tr")
        return any(row.text.strip() for row in rows)

    wait.until(table_has_text)
    time.sleep(1)  # Extra delay for rendering


def parse_table(driver: webdriver.Chrome) -> list[dict]:
    """Parse the quarterly reports table and extract PDF links and metadata."""
    rows = driver.find_elements(By.CSS_SELECTOR,
                                "div.tab-pane.active table.data-table tbody tr")
    reports = []

    for row in rows:
        cells = row.find_elements(By.CSS_SELECTOR, "td")
        if len(cells) < 2:
            continue

        report_cell = cells[1]
        report_text = report_cell.text.strip()
        if not report_text:
            continue

        pdf_links = [
            a.get_attribute("href")
            for a in report_cell.find_elements(By.TAG_NAME, "a")
            if a.get_attribute("href") and a.get_attribute("href").lower().endswith(".pdf")
        ]
        if not pdf_links:
            continue

        # Extract date
        date_match = DATE_REGEX.search(report_text)
        if not date_match:
            # Skip if the report text doesn't contain a recognizable date
            continue

        raw_date = date_match.group(1)
        normalized_date = re.sub(r"[\/\.\s]+", "-", raw_date)

        # Clean title
        title_only = re.sub(DATE_REGEX, "", report_text).strip()
        if not title_only:
            # Skip if title is empty after removing date
            continue

        safe_title = re.sub(r"\s+", "_", title_only)

        reports.append({
            "title": safe_title,
            "date": normalized_date,
            "pdf_url": pdf_links[0]
        })

    return reports


def get_safe_company_name(driver: webdriver.Chrome, symbol: str) -> str:
    """Extract the company name from the page and make it filesystem-safe."""
    try:
        element = driver.find_element(By.CSS_SELECTOR, "div.company-name h4")
        company_name = element.text.strip()
        safe_name = re.sub(r"[^\w\d-]+", "_", company_name)
        return safe_name
    except Exception:
        logger.warning("Could not find company name, using symbol instead.")
        return symbol


def download_pdf(report: dict, download_dir: str) -> str | None:
    """Download a single PDF report and return the file path if successful."""
    os.makedirs(download_dir, exist_ok=True)
    filename = f"{report['date']}_{report['title']}.pdf"
    filepath = os.path.join(download_dir, filename)

    if os.path.exists(filepath):
        logger.info("Skipping existing file: %s", filename)
        return None 

    try:
        logger.info("Downloading: %s", report['pdf_url'])
        response = requests.get(report['pdf_url'], timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        with open(filepath, "wb") as f:
            f.write(response.content)
        logger.info("Saved: %s", filepath)
        return filepath
    except requests.RequestException as e:
        logger.error("Failed to download %s: %s", report['pdf_url'], e)
        return None


def download_reports_in_batches(reports: list[dict], download_dir: str) -> list[str]:
    """Download PDF reports in parallel using multiprocessing."""
    batch_size = min(BATCH_SIZE, cpu_count())
    args = [(report, download_dir) for report in reports]

    with Pool(batch_size) as pool:
        results = pool.starmap(download_pdf, args)

    # Filter out None (failed downloads)
    return [path for path in results if path]


def main(company_symbol: str) -> list[str]:
    """
    Main workflow to download quarterly reports for a given company symbol.

    Args:
        company_symbol (str): The company symbol from CSE.

    Returns:
        list[str]: Paths to successfully downloaded (or existing) PDF files.
    """
    driver = setup_driver()
    downloaded_files = []
    try:
        driver.get(BASE_URL.format(symbol=company_symbol))
        time.sleep(1)

        safe_company_name = get_safe_company_name(driver, company_symbol)
        download_dir = os.path.join(DOWNLOAD_DIR, safe_company_name)

        wait_for_table(driver)
        reports = parse_table(driver)

        if reports:
            downloaded_files = download_reports_in_batches(reports, download_dir)
        else:
            logger.warning("No reports found for %s", company_symbol)
    finally:
        driver.quit()
        logger.info("Done downloading all PDFs.")

    return downloaded_files



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Download quarterly reports from CSE.")
    parser.add_argument("company_symbol", type=str,
                        help="Company symbol (value after symbol= in URL)")
    args = parser.parse_args()

    main(args.company_symbol)

