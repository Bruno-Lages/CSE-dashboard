# 📈 CSE Financial Dashboard

This repository presents an end-to-end **ETL (Extract, Transform, Load) pipeline** and a **Streamlit-powered interactive dashboard** designed for in-depth analysis of quarterly financial data from selected publicly listed companies.

The solution fully automates data acquisition, complex document parsing, financial metric calculation, visualization, and LLM-driven interactive querying for rapid business intelligence.

---

## Core Solution and Features

The project is built around five main components that execute a complete data lifecycle:

1.  **Automated Data Scraping (`web_scrapper.py`):** Uses **Selenium/WebDriver** to navigate the company profiles section of the exchange website, identify relevant documents, and download quarterly financial report PDFs.
2.  **Intelligent PDF Parsing (`table_converter.py`):** Utilizes **PDFPlumber** and advanced layout analysis (word grouping, column detection, title filtering) to convert unstructured PDF table data into clean, structured JSON. This step is critical for handling variations in report structure.
3.  **Financial ETL (`metrics_builder.py`):** Extracts essential **Profit & Loss (P&L)** metrics, including **Revenue, COGS, Gross Profit, Operating Expenses, Operating Income, and Net Income**. It computes key ratios like **Net Margin %** and **Year-over-Year (YoY) Growth**.
4.  **Pipeline Orchestration (`pipeline_orchestrator.py`):** Manages the entire ETL process, performing an incremental update of the core `dataset.csv` file, ensuring no data duplication and that the latest information is used.
5.  **Interactive Dashboard & LLM Chat (`Home.py` & `Chatbot.py`):** A powerful **Streamlit** application provides **historical time-series analysis**, **annual summaries**, and **profitability comparisons**. It integrates a **Qwen-powered LLM chat system** running locally for interactive querying of the financial dataset.
---

## Project Structure

All core Python components and the dashboard application reside within the **`/dashboard`** folder.

* `pipeline_orchestrator.py`: Orchestrates the entire ETL process.
* `web_scrapper.py`, `table_converter.py`, `metrics_builder.py`: Core ETL modules (Scraping, PDF Parsing, Metric Extraction).
* `Home.py`: The main **Streamlit** dashboard and integrated LLM chat application.
* `/pages/Chatbot.py`: The dedicated page for the **LLM-driven financial query system**, powered by the Qwen model.
* `run.sh`: Simple script used to launch the application.
* `requirements.txt`: Lists all Python dependencies.
* `exploration.ipynb`: Notebook for initial data exploration and testing during development.

---

## Quick Start and Installation

### 1. Requirements

This project requires **Python 3.11**.

The `requirements.txt` file contains two sets of libraries:
* **Production Libraries:** Necessary for running the ETL pipeline and the Streamlit dashboard/chat application (`pandas`, `selenium`, `streamlit`, etc.).
* **Development/Exploration Libraries:** Included for historical record, primarily used during the initial development phases of PDF table extraction and data validation (e.g., `camelot-py`, `notebook`).

### 2. Installation and Setup

```bash
# Clone the repository
git clone [https://github.com/YourUsername/CSE-dashboard.git](https://github.com/YourUsername/CSE-dashboard.git)
cd CSE-dashboard

# Install Python dependencies
pip install -r requirements.txt
```

### 3.Execution
Run the launch script. This executes the pipeline_orchestrator.py to refresh the financial dataset and then automatically launches the Streamlit application in your web browser.

```bash
bash run.sh
```

