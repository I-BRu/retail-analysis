"""Cohort analysis module for retail customer retention analysis.

This module provides functions for cohort-based customer analysis including:
- Cohort creation based on first purchase date
- Retention rate calculation and visualization
- Cohort revenue analysis
- Cohort size tracking
- Customer lifecycle analysis
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Tuple, Dict, Optional, List


# Color palette for cohort visualizations
COHORT_COLORS = [
    "#FF9999",  # Pastel red/coral
    "#99D6FF",  # Pastel blue
    "#FFB366",  # Pastel orange
    "#99E699",  # Pastel green
    "#FFEB99",  # Pastel yellow
    "#CC99FF",  # Pastel purple
]


def create_cohorts(
    df: pd.DataFrame,
    customer_id_col: str = "customer_id",
    transaction_date_col: str = "transaction_date",
    cohort_period: str = "M",
) -> pd.DataFrame:
    """Create customer cohorts based on first purchase date.
    
    Args:
        df: DataFrame with transaction data
        customer_id_col: Column name for customer ID
        transaction_date_col: Column name for transaction date
        cohort_period: Period for cohort grouping ('M' for month, 'Q' for quarter, 'W' for week)
    
    Returns:
        DataFrame with cohort information added
    """
    df = df.copy()
    
    # Ensure transaction_date is datetime
    df[transaction_date_col] = pd.to_datetime(df[transaction_date_col])
    
    # Get first purchase date per customer
    first_purchase = df.groupby(customer_id_col)[transaction_date_col].min().reset_index()
    first_purchase.columns = [customer_id_col, "first_purchase_date"]
    
    # Merge back to original dataframe
    df = df.merge(first_purchase, on=customer_id_col)
    
    # Create cohort period (month/quarter of first purchase)
    df["cohort"] = df["first_purchase_date"].dt.to_period(cohort_period)
    
    # Create transaction period
    df["transaction_period"] = df[transaction_date_col].dt.to_period(cohort_period)
    
    # Calculate periods since first purchase
    df["periods_since_first"] = (
        df["transaction_period"].astype("int64") - df["cohort"].astype("int64")
    )
    
    return df


def calculate_retention_matrix(
    df: pd.DataFrame,
    customer_id_col: str = "customer_id",
    as_percentage: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate customer retention matrix by cohort.
    
    Args:
        df: DataFrame with cohort information (output from create_cohorts)
        customer_id_col: Column name for customer ID
        as_percentage: If True, return percentages; if False, return absolute counts
    
    Returns:
        Tuple of (retention_matrix, cohort_sizes)
    """
    # Count unique customers per cohort and period
    cohort_data = df.groupby(["cohort", "periods_since_first"])[customer_id_col].nunique().reset_index()
    cohort_data.columns = ["cohort", "period", "customers"]
    
    # Pivot to create matrix
    retention_matrix = cohort_data.pivot(index="cohort", columns="period", values="customers")
    
    # Get cohort sizes (customers at period 0)
    cohort_sizes = retention_matrix[0].copy()
    
    if as_percentage:
        # Calculate retention as percentage of initial cohort
        retention_matrix = retention_matrix.divide(cohort_sizes, axis=0) * 100
    
    return retention_matrix, cohort_sizes


def calculate_cohort_revenue(
    df: pd.DataFrame,
    revenue_col: str = "total_sales",
    customer_id_col: str = "customer_id",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate revenue by cohort and period.
    
    Args:
        df: DataFrame with cohort information (output from create_cohorts)
        revenue_col: Column name for revenue/sales amount
        customer_id_col: Column name for customer ID
    
    Returns:
        Tuple of (revenue_matrix, average_revenue_per_customer)
    """
    # Calculate total revenue per cohort and period
    revenue_data = df.groupby(["cohort", "periods_since_first"]).agg({
        revenue_col: "sum",
        customer_id_col: "nunique"
    }).reset_index()
    revenue_data.columns = ["cohort", "period", "total_revenue", "customers"]
    
    # Calculate average revenue per customer
    revenue_data["avg_revenue"] = revenue_data["total_revenue"] / revenue_data["customers"]
    
    # Create revenue matrix
    revenue_matrix = revenue_data.pivot(index="cohort", columns="period", values="total_revenue")
    avg_revenue_matrix = revenue_data.pivot(index="cohort", columns="period", values="avg_revenue")
    
    return revenue_matrix, avg_revenue_matrix


def calculate_cohort_metrics(
    df: pd.DataFrame,
    customer_id_col: str = "customer_id",
    revenue_col: str = "total_sales",
) -> pd.DataFrame:
    """Calculate summary metrics per cohort.
    
    Args:
        df: DataFrame with cohort information (output from create_cohorts)
        customer_id_col: Column name for customer ID
        revenue_col: Column name for revenue/sales amount
    
    Returns:
        DataFrame with cohort-level metrics
    """
    cohort_metrics = df.groupby("cohort").agg({
        customer_id_col: "nunique",
        revenue_col: ["sum", "mean"],
        "periods_since_first": "max",
    }).reset_index()
    
    cohort_metrics.columns = [
        "cohort", "total_customers", "total_revenue", 
        "avg_revenue_per_transaction", "max_lifetime_periods"
    ]
    
    # Calculate average revenue per customer
    cohort_metrics["avg_revenue_per_customer"] = (
        cohort_metrics["total_revenue"] / cohort_metrics["total_customers"]
    )
    
    return cohort_metrics


def calculate_churn_by_cohort(
    df: pd.DataFrame,
    customer_id_col: str = "customer_id",
    churned_col: str = "churned",
) -> pd.DataFrame:
    """Calculate churn rate by cohort.
    
    Args:
        df: DataFrame with cohort information and churn status
        customer_id_col: Column name for customer ID
        churned_col: Column name for churn indicator
    
    Returns:
        DataFrame with churn statistics per cohort
    """
    # Get unique customers per cohort with their churn status
    customer_cohort = df.groupby(customer_id_col).agg({
        "cohort": "first",
        churned_col: "first"  # Assumes churn status is consistent per customer
    }).reset_index()
    
    # Convert churned to boolean/int if it's string
    if customer_cohort[churned_col].dtype == "object":
        customer_cohort[churned_col] = customer_cohort[churned_col].map(
            {"Yes": 1, "No": 0, True: 1, False: 0}
        )
    
    # Calculate churn rate per cohort
    churn_by_cohort = customer_cohort.groupby("cohort").agg({
        customer_id_col: "count",
        churned_col: ["sum", "mean"]
    }).reset_index()
    
    churn_by_cohort.columns = ["cohort", "total_customers", "churned_customers", "churn_rate"]
    churn_by_cohort["churn_rate_pct"] = churn_by_cohort["churn_rate"] * 100
    
    return churn_by_cohort


def create_retention_heatmap(
    retention_matrix: pd.DataFrame,
    title: str = "Customer Retention by Cohort",
    colorscale: str = "Blues",
    show_values: bool = True,
) -> go.Figure:
    """Create a heatmap visualization of customer retention.
    
    Args:
        retention_matrix: Retention matrix from calculate_retention_matrix
        title: Plot title
        colorscale: Plotly colorscale name
        show_values: Whether to show values in cells
    
    Returns:
        Plotly Figure object
    """
    # Prepare data for heatmap
    z_data = retention_matrix.values
    x_labels = [f"Period {int(col)}" for col in retention_matrix.columns]
    y_labels = [str(idx) for idx in retention_matrix.index]
    
    # Create text annotations
    if show_values:
        text = [[f"{val:.1f}%" if not np.isnan(val) else "" for val in row] for row in z_data]
    else:
        text = None
    
    fig = go.Figure(data=go.Heatmap(
        z=z_data,
        x=x_labels,
        y=y_labels,
        colorscale=colorscale,
        text=text,
        texttemplate="%{text}",
        textfont={"size": 10},
        hoverongaps=False,
        colorbar=dict(title="Retention %"),
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title="Periods Since First Purchase",
        yaxis_title="Cohort (First Purchase Period)",
        height=max(400, len(y_labels) * 30),
        yaxis=dict(autorange="reversed"),  # Most recent cohort at top
    )
    
    return fig


def create_cohort_size_chart(
    cohort_sizes: pd.Series,
    title: str = "Cohort Sizes Over Time",
) -> go.Figure:
    """Create a bar chart showing cohort sizes.
    
    Args:
        cohort_sizes: Series with cohort as index and customer count as values
        title: Plot title
    
    Returns:
        Plotly Figure object
    """
    fig = go.Figure(data=[
        go.Bar(
            x=[str(idx) for idx in cohort_sizes.index],
            y=cohort_sizes.values,
            marker_color=COHORT_COLORS[0],
            text=cohort_sizes.values,
            textposition="auto",
        )
    ])
    
    fig.update_layout(
        title=title,
        xaxis_title="Cohort (First Purchase Period)",
        yaxis_title="Number of Customers",
        showlegend=False,
    )
    
    return fig


def create_retention_curve(
    retention_matrix: pd.DataFrame,
    selected_cohorts: Optional[List[str]] = None,
    title: str = "Retention Curves by Cohort",
) -> go.Figure:
    """Create line chart showing retention curves for selected cohorts.
    
    Args:
        retention_matrix: Retention matrix from calculate_retention_matrix
        selected_cohorts: List of cohort labels to include (None for all)
        title: Plot title
    
    Returns:
        Plotly Figure object
    """
    fig = go.Figure()
    
    cohorts_to_plot = selected_cohorts if selected_cohorts else retention_matrix.index.tolist()
    
    colors = px.colors.qualitative.Set2
    
    for i, cohort in enumerate(cohorts_to_plot):
        if cohort in retention_matrix.index or str(cohort) in [str(c) for c in retention_matrix.index]:
            cohort_data = retention_matrix.loc[cohort].dropna()
            fig.add_trace(go.Scatter(
                x=cohort_data.index,
                y=cohort_data.values,
                mode="lines+markers",
                name=str(cohort),
                line=dict(color=colors[i % len(colors)]),
            ))
    
    fig.update_layout(
        title=title,
        xaxis_title="Periods Since First Purchase",
        yaxis_title="Retention Rate (%)",
        yaxis=dict(range=[0, 105]),
        legend_title="Cohort",
        hovermode="x unified",
    )
    
    return fig


def create_average_retention_curve(
    retention_matrix: pd.DataFrame,
    title: str = "Average Retention Rate Across Cohorts",
) -> go.Figure:
    """Create a line chart showing average retention across all cohorts.
    
    Args:
        retention_matrix: Retention matrix from calculate_retention_matrix
        title: Plot title
    
    Returns:
        Plotly Figure object
    """
    # Calculate average retention at each period (ignoring NaN)
    avg_retention = retention_matrix.mean(axis=0, skipna=True)
    std_retention = retention_matrix.std(axis=0, skipna=True)
    
    fig = go.Figure()
    
    # Add confidence band
    fig.add_trace(go.Scatter(
        x=list(avg_retention.index) + list(avg_retention.index)[::-1],
        y=list(avg_retention + std_retention) + list(avg_retention - std_retention)[::-1],
        fill="toself",
        fillcolor="rgba(99, 110, 250, 0.2)",
        line=dict(color="rgba(255,255,255,0)"),
        hoverinfo="skip",
        showlegend=False,
    ))
    
    # Add main line
    fig.add_trace(go.Scatter(
        x=avg_retention.index,
        y=avg_retention.values,
        mode="lines+markers",
        name="Average Retention",
        line=dict(color="rgb(99, 110, 250)", width=3),
        marker=dict(size=8),
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title="Periods Since First Purchase",
        yaxis_title="Average Retention Rate (%)",
        yaxis=dict(range=[0, 105]),
        showlegend=True,
        hovermode="x unified",
    )
    
    return fig


def create_cohort_revenue_heatmap(
    revenue_matrix: pd.DataFrame,
    title: str = "Revenue by Cohort and Period",
    colorscale: str = "Greens",
) -> go.Figure:
    """Create a heatmap of revenue by cohort and period.
    
    Args:
        revenue_matrix: Revenue matrix from calculate_cohort_revenue
        title: Plot title
        colorscale: Plotly colorscale name
    
    Returns:
        Plotly Figure object
    """
    z_data = revenue_matrix.values
    x_labels = [f"Period {int(col)}" for col in revenue_matrix.columns]
    y_labels = [str(idx) for idx in revenue_matrix.index]
    
    # Format revenue values
    text = [[f"${val:,.0f}" if not np.isnan(val) else "" for val in row] for row in z_data]
    
    fig = go.Figure(data=go.Heatmap(
        z=z_data,
        x=x_labels,
        y=y_labels,
        colorscale=colorscale,
        text=text,
        texttemplate="%{text}",
        textfont={"size": 9},
        hoverongaps=False,
        colorbar=dict(title="Revenue ($)"),
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title="Periods Since First Purchase",
        yaxis_title="Cohort (First Purchase Period)",
        height=max(400, len(y_labels) * 30),
        yaxis=dict(autorange="reversed"),
    )
    
    return fig


def create_churn_by_cohort_chart(
    churn_by_cohort: pd.DataFrame,
    title: str = "Churn Rate by Cohort",
) -> go.Figure:
    """Create a bar chart showing churn rate by cohort.
    
    Args:
        churn_by_cohort: DataFrame from calculate_churn_by_cohort
        title: Plot title
    
    Returns:
        Plotly Figure object
    """
    fig = go.Figure()
    
    # Add churn rate bars
    fig.add_trace(go.Bar(
        x=[str(c) for c in churn_by_cohort["cohort"]],
        y=churn_by_cohort["churn_rate_pct"],
        marker_color=COHORT_COLORS[0],
        text=[f"{v:.1f}%" for v in churn_by_cohort["churn_rate_pct"]],
        textposition="auto",
        name="Churn Rate",
    ))
    
    # Add cohort size as secondary info
    fig.add_trace(go.Scatter(
        x=[str(c) for c in churn_by_cohort["cohort"]],
        y=churn_by_cohort["total_customers"],
        mode="lines+markers",
        name="Cohort Size",
        yaxis="y2",
        line=dict(color=COHORT_COLORS[1], width=2),
        marker=dict(size=8),
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title="Cohort (First Purchase Period)",
        yaxis_title="Churn Rate (%)",
        yaxis2=dict(
            title="Cohort Size",
            overlaying="y",
            side="right",
        ),
        legend=dict(x=0.02, y=0.98),
        hovermode="x unified",
    )
    
    return fig


def create_cohort_summary_table(
    cohort_metrics: pd.DataFrame,
    churn_by_cohort: pd.DataFrame,
) -> pd.DataFrame:
    """Create a summary table combining cohort metrics and churn data.
    
    Args:
        cohort_metrics: DataFrame from calculate_cohort_metrics
        churn_by_cohort: DataFrame from calculate_churn_by_cohort
    
    Returns:
        Combined summary DataFrame
    """
    # Merge the dataframes
    summary = cohort_metrics.merge(
        churn_by_cohort[["cohort", "churned_customers", "churn_rate_pct"]],
        on="cohort",
        how="left"
    )
    
    # Format the cohort column
    summary["cohort"] = summary["cohort"].astype(str)
    
    # Round numeric columns
    numeric_cols = ["total_revenue", "avg_revenue_per_transaction", 
                    "avg_revenue_per_customer", "churn_rate_pct"]
    for col in numeric_cols:
        if col in summary.columns:
            summary[col] = summary[col].round(2)
    
    # Rename columns for display
    summary = summary.rename(columns={
        "cohort": "Cohort",
        "total_customers": "Total Customers",
        "total_revenue": "Total Revenue ($)",
        "avg_revenue_per_transaction": "Avg Revenue/Transaction ($)",
        "avg_revenue_per_customer": "Avg Revenue/Customer ($)",
        "max_lifetime_periods": "Max Lifetime (Periods)",
        "churned_customers": "Churned Customers",
        "churn_rate_pct": "Churn Rate (%)",
    })
    
    return summary


def calculate_customer_lifecycle(
    df: pd.DataFrame,
    customer_id_col: str = "customer_id",
    transaction_date_col: str = "transaction_date",
) -> pd.DataFrame:
    """Calculate customer lifecycle metrics.
    
    Args:
        df: DataFrame with transaction data
        customer_id_col: Column name for customer ID
        transaction_date_col: Column name for transaction date
    
    Returns:
        DataFrame with customer lifecycle metrics
    """
    df = df.copy()
    df[transaction_date_col] = pd.to_datetime(df[transaction_date_col])
    
    lifecycle = df.groupby(customer_id_col).agg({
        transaction_date_col: ["min", "max", "count"],
    }).reset_index()
    
    lifecycle.columns = [customer_id_col, "first_purchase", "last_purchase", "transaction_count"]
    
    # Calculate customer lifespan in days
    lifecycle["lifespan_days"] = (
        lifecycle["last_purchase"] - lifecycle["first_purchase"]
    ).dt.days
    
    # Calculate average days between purchases
    lifecycle["avg_days_between_purchases"] = (
        lifecycle["lifespan_days"] / (lifecycle["transaction_count"] - 1)
    ).replace([np.inf, -np.inf], 0).fillna(0)
    
    return lifecycle


def create_lifecycle_distribution(
    lifecycle_df: pd.DataFrame,
    metric: str = "lifespan_days",
    title: str = "Customer Lifespan Distribution",
) -> go.Figure:
    """Create histogram of customer lifecycle metrics.
    
    Args:
        lifecycle_df: DataFrame from calculate_customer_lifecycle
        metric: Column to plot ('lifespan_days' or 'avg_days_between_purchases')
        title: Plot title
    
    Returns:
        Plotly Figure object
    """
    fig = px.histogram(
        lifecycle_df,
        x=metric,
        nbins=30,
        title=title,
        color_discrete_sequence=[COHORT_COLORS[1]],
    )
    
    # Add mean line
    mean_val = lifecycle_df[metric].mean()
    fig.add_vline(
        x=mean_val,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Mean: {mean_val:.1f}",
        annotation_position="top right",
    )
    
    fig.update_layout(
        xaxis_title=metric.replace("_", " ").title(),
        yaxis_title="Number of Customers",
        showlegend=False,
    )
    
    return fig
