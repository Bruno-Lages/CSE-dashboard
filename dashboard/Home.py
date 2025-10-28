import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import os
import logging
from typing import Any
from pipeline_orchestrator import run_extraction_pipeline


# --- Configuration ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- Constants ---
DATA_FILE_PATH: str = "dataset.csv"

CURRENCY_FORMAT: str = "${:,.0f}" 

# Financial metrics available for selection and computation
FINANCIAL_METRICS: List[str] = [
    'Revenue', 'COGS', 'Gross Profit', 'Operating Expenses', 
    'Operating Income', 'Net Income'
]

# Computed metrics (percentages and growth rates)
COMPUTED_METRICS: List[str] = [
    'Gross Margin %', 'Operating Margin %', 'Net Margin %', 
    'Revenue YoY %', 'Net Income YoY %'
]

ALL_METRICS: List[str] = FINANCIAL_METRICS + COMPUTED_METRICS

# Core KPIs used for the card display
CARD_KPIS: List[str] = ["Revenue", "Net Income", "Net Margin %"]

# --- Data Loading and Preprocessing ---

@st.cache_data
def load_and_prepare_data(file_path: str) -> Optional[pd.DataFrame]:
    """
    Loads the financial dataset, cleans it, computes additional metrics,
    and calculates Year-over-Year growth rates.
    """
    if not os.path.exists(file_path):
        logger.error(f"Data file not found at: {file_path}")
        st.error(f"Error: Data file **'{file_path}'** not found. Please ensure the extraction script ran successfully.")
        return None
    
    try:
        df = pd.read_csv(file_path)
        
        df['Period'] = pd.to_datetime(df['Period'])
        df = df.sort_values(by=['Company', 'Period']).reset_index(drop=True)
        
        df['Year'] = df['Period'].dt.year
        df['Quarter'] = df['Period'].dt.quarter
        
        # Compute Margin Percentages (handle division by zero by replacing 0 with NaN)
        df['Gross Margin %'] = (df['Gross Profit'] / df['Revenue'].replace(0, np.nan)) * 100
        df['Operating Margin %'] = (df['Operating Income'] / df['Revenue'].replace(0, np.nan)) * 100
        df['Net Margin %'] = (df['Net Income'] / df['Revenue'].replace(0, np.nan)) * 100

        # Compute Year-over-Year (YoY) Growth %
        df['Revenue YoY %'] = df.groupby('Company')['Revenue'].pct_change() * 100
        df['Net Income YoY %'] = df.groupby('Company')['Net Income'].pct_change() * 100

        logger.info("Data loaded and preprocessed successfully.")
        return df
    
    except Exception as e:
        logger.error(f"Error loading or processing data: {e}", exc_info=True)
        st.error(f"An unexpected error occurred during data loading: {e}")
        return None
    
    

# --- UI & Filtering Functions ---

def get_filters(df: pd.DataFrame) -> Tuple[List[str], List[str], List[int]]:
    """Defines and returns all selected filters from the sidebar."""
    st.sidebar.header("Dashboard Filters")

    companies = df['Company'].unique()
    selected_companies = st.sidebar.multiselect(
        "Select Companies", 
        companies, 
        default=companies
    )

    selected_metrics = st.sidebar.multiselect(
        "Select Metrics to Compare", 
        ALL_METRICS, 
        default=['Revenue', 'Net Income', 'Net Margin %']
    )

    quarters = sorted(df['Quarter'].unique())
    selected_quarters = st.sidebar.multiselect(
        "Filter by Quarter (leave empty for all)", 
        quarters,
        default=[]
    )
    
    return selected_companies, selected_metrics, selected_quarters

def filter_data(df: pd.DataFrame, selected_companies: List[str], selected_quarters: List[int]) -> pd.DataFrame:
    """Applies company and quarter filters to the DataFrame."""
    df_filtered = df[df['Company'].isin(selected_companies)].copy()

    if selected_quarters:
        df_filtered = df_filtered[df_filtered['Quarter'].isin(selected_quarters)]
        
    return df_filtered

# --- Visualization Helpers ---

def create_line_chart(df: pd.DataFrame, company: str, metrics: List[str], percentuage: bool = False) -> go.Figure:
    """
    Creates a line chart for selected metrics with the minimal title format:
    'Company | Metric 1, Metric 2, ...'
    """
    company_df = df[df['Company'] == company]
    fig = go.Figure()
    
    for metric in metrics:
        fig.add_trace(go.Scatter(
            x=company_df['Period'],
            y=company_df[metric],
            mode='lines+markers',
            name=metric,
            marker=dict(size=8),
            line=dict(width=3)
        ))
    
    y_title = "Percentage (%)" if percentuage else None
    
    metrics_list_str = ", ".join(metrics)
    chart_title = f"{company} | {metrics_list_str}"
        
    fig.update_layout(
        title={'text': chart_title, 'x': 0.05, 'xanchor': 'left'},
        hovermode="x unified",
        yaxis_title=y_title,
        legend_title="Metrics",
        template="plotly_dark", 
        height=450,
        
        margin=dict(t=80, b=50),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.15,
            xanchor="center",
            x=0.5
        )
    )
    return fig

def create_annual_summary_chart(annual_df: pd.DataFrame, company: str, metrics: List[str]) -> go.Figure:
    """Creates a grouped bar chart for annual summary metrics for a single company with improved styling."""
    company_annual = annual_df[annual_df['Company'] == company]
    fig = go.Figure()
    
    for metric in metrics:
        fig.add_trace(go.Bar(
            x=company_annual['Year'],
            y=company_annual[metric],
            name=metric,
            text=company_annual[metric].apply(lambda x: CURRENCY_FORMAT.format(x) if x is not None else ""),
            textposition='outside'
        ))
    
    fig.update_layout(
        barmode='group',
        title={'text': f"Annual Financial Sum: **{company}**", 'x': 0.05, 'xanchor': 'left'},
        xaxis_title="Fiscal Year",
        yaxis_title="Currency Value",
        legend_title="Metrics",
        template="plotly_dark",
        height=450,
        margin=dict(t=50, b=50),
        xaxis=dict(tickmode='array', tickvals=company_annual['Year'])
    )
    return fig

def create_heatmap_chart(df: pd.DataFrame) -> px.imshow:
    """Creates a heatmap visualizing Net Income comparison across companies and years with improved styling."""
    heatmap_df = df.groupby(['Year', 'Company'])['Net Income'].sum().reset_index()
    heatmap_pivot = heatmap_df.pivot(index='Year', columns='Company', values='Net Income')
    
    fig_heat = px.imshow(
        heatmap_pivot,
        color_continuous_scale='rdbu', 
        aspect='auto',
        text_auto=".2s", 
        labels=dict(color="Net Income (Sum)", x="Company", y="Year"),
        title="Inter-Company Net Income Comparison (Heatmap)"
    )
    
    fig_heat.update_layout(
        template="plotly_dark",
        title={'x': 0.05, 'xanchor': 'left'}
    )
    fig_heat.update_xaxes(side="top")
    return fig_heat

# --- Display Components ---

def display_kpi_cards(df_filtered: pd.DataFrame, selected_companies: List[str]):
    """
    Displays key metrics for the latest available period in a flexible, card-based layout.
    Each company gets 3 cards: Revenue, Net Income, and Net Margin.
    """
    st.header("Key Indicators")
    
    latest_period = df_filtered['Period'].max()
    st.caption(f"Latest reported period: **{latest_period.strftime('%b %d, %Y')}**")

    latest_data = df_filtered[df_filtered['Period'] == latest_period]
    
    # Calculate the total number of metrics to display (3 per company)
    total_metrics_to_display = len(selected_companies) * 3
    if total_metrics_to_display == 0: return

    # Use a flexible column layout, max 6 columns wide to keep cards readable
    cols = st.columns(min(6, total_metrics_to_display))
    
    col_idx = 0
    
    for company in selected_companies:
        company_data = latest_data[latest_data['Company'] == company]
        
        if company_data.empty:
            st.warning(f"No data for {company} in the latest period.")
            continue
            
        rev = company_data['Revenue'].values[0]
        net_inc = company_data['Net Income'].values[0]
        net_margin = company_data['Net Margin %'].values[0]
        rev_yoy = company_data['Revenue YoY %'].values[0]
        net_inc_yoy = company_data['Net Income YoY %'].values[0]

        # 1. Revenue Card (Primary KPI with YoY delta)
        if col_idx < len(cols):
            with cols[col_idx]:
                delta_text = f"{rev_yoy:.2f}% YoY" if not pd.isna(rev_yoy) else "No YoY Data"
                st.metric(
                    label=f"**{company}** | Revenue",
                    value=CURRENCY_FORMAT.format(rev),
                    delta=delta_text,
                    delta_color="normal"
                )
            col_idx += 1

        # 2. Net Income Card (Value with YoY delta)
        if col_idx < len(cols):
            with cols[col_idx]:
                delta_net = f"{net_inc_yoy:.2f}% YoY" if not pd.isna(net_inc_yoy) else "No YoY Data"
                st.metric(
                    label=f"**{company}** | Net Income",
                    value=CURRENCY_FORMAT.format(net_inc),
                    delta=delta_net,
                    delta_color="normal"
                )
            col_idx += 1

        # 3. Net Margin % Card (Value only)
        if col_idx < len(cols):
            with cols[col_idx]:
                st.metric(
                    label=f"**{company}** | Net Margin",
                    value=f"{net_margin:.2f}%",
                    delta=None # Margins don't need delta in this specific card
                )
            col_idx += 1
                
    st.markdown("---")

def display_quarterly_charts(df_filtered: pd.DataFrame, selected_companies: List[str], selected_metrics: List[str]):
    """
    Displays quarterly time series charts, separating absolute financial metrics 
    from percentage metrics into two distinct plots per company.
    """
    st.subheader("Quarterly Performance: Time Series Analysis")
    
    if not selected_metrics:
        st.info("Please select at least one metric in the sidebar to view the time series charts.")
        return
        
    absolute_metrics = [m for m in selected_metrics if m in FINANCIAL_METRICS]
    percentage_metrics = [m for m in selected_metrics if m in COMPUTED_METRICS]

    for company in selected_companies:
        st.markdown(f"### {company}")
        
        # Create a container for the two plots side-by-side
        cols = st.columns(2)
        
        # 1. Absolute Values Plot
        if absolute_metrics:
            with cols[0]:
                fig_abs = create_line_chart(df_filtered, company, absolute_metrics)
                st.plotly_chart(fig_abs, use_container_width=True)
        elif not percentage_metrics:
             with cols[0]:
                 st.info("No Absolute or Percentage metrics selected for time series display.")

        # 2. Percentage Values Plot
        if percentage_metrics:
            with cols[1]:
                fig_pct = create_line_chart(df_filtered, company, percentage_metrics, percentuage=True)
                st.plotly_chart(fig_pct, use_container_width=True)
        
        st.markdown("---")
    
def display_annual_summary(df_filtered: pd.DataFrame, selected_companies: List[str], selected_metrics: List[str]):
    """Displays annual summary bar charts."""
    st.subheader("Annual Summary Comparison")
    
    annual_df = df_filtered.groupby(['Company', 'Year'])[FINANCIAL_METRICS].sum().reset_index()
    bar_metrics = [m for m in selected_metrics if m in FINANCIAL_METRICS]

    if bar_metrics:
        # Display charts in two columns
        cols = st.columns(2)
        for i, company in enumerate(selected_companies):
            fig = create_annual_summary_chart(annual_df, company, bar_metrics)
            cols[i % 2].plotly_chart(fig, use_container_width=True)
    else:
        st.info("Annual Summary displays absolute financial metrics (Revenue, Profit, etc.). Select them in the sidebar to view.")

    st.markdown("---")

def display_heatmap_comparison(df_filtered: pd.DataFrame, selected_companies: List[str]):
    """Displays the Net Income Heatmap."""
    st.subheader("Inter-Company Profitability (Heatmap)")

    if len(selected_companies) > 1:
        fig_heat = create_heatmap_chart(df_filtered)
        st.plotly_chart(fig_heat, use_container_width=True)
    else:
        st.info("Select at least two companies to generate the inter-company heatmap comparison.")
        
    st.markdown("---")

# --- Main Application Orchestrator ---

def main_app():
    """Orchestrates the entire Streamlit dashboard application."""
    # Set a clean, modern page configuration
    st.set_page_config(
        layout="wide", 
        page_title="Financial Dashboard", 
        initial_sidebar_state="expanded"
    )

    if st.button("🔄 Refresh Dataset"):
    with st.spinner("Updating..."):
        df = run_extraction_pipeline()
    st.success("Dataset updated successfully!")
    
    df = load_and_prepare_data(DATA_FILE_PATH)
    if df is None or df.empty:
        st.stop()
        
    # 1. Get Filters
    selected_companies, selected_metrics, selected_quarters = get_filters(df)
    
    # 2. Filter Data
    df_filtered = filter_data(df, selected_companies, selected_quarters)

    if df_filtered.empty:
        st.warning("No data found for the selected combination of companies and quarters.")
        return

    # 3. Display Components
    display_kpi_cards(df_filtered, selected_companies)
    display_quarterly_charts(df_filtered, selected_companies, selected_metrics)
    display_annual_summary(df_filtered, selected_companies, selected_metrics)
    display_heatmap_comparison(df_filtered, selected_companies)

    # 4. Raw Data Toggle
    if st.checkbox("Show Raw Data Table"):
        st.subheader("Raw Data (First 1000 Rows)")
        st.dataframe(df_filtered.head(1000).style.format({
            col: CURRENCY_FORMAT for col in FINANCIAL_METRICS
        }).format({
            col: "{:.2f}%" for col in COMPUTED_METRICS
        }))

# --- Run App ---
if __name__ == "__main__":
    main_app()