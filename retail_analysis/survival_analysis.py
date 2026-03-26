"""Survival analysis module using Kaplan-Meier estimator and Cox Proportional Hazards."""

import pandas as pd
import numpy as np
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.utils import concordance_index
from lifelines.statistics import multivariate_logrank_test, logrank_test
import plotly.graph_objects as go
from typing import Tuple, Dict, List, Optional


def create_survival_curve(df: pd.DataFrame) -> tuple[go.Figure, dict]:
    """Create a Kaplan-Meier survival curve for customer churn.
    
    Uses membership_years as the duration and churned as the event.
    
    Args:
        df: DataFrame with customer data including membership_years and churned columns.
        
    Returns:
        Tuple of (Plotly figure object with the survival curve, dict with metrics).
    """
    # Get unique customers (latest transaction per customer)
    df_sorted = df.sort_values('transaction_date', ascending=False)
    customers = df_sorted.drop_duplicates(subset=["customer_id"], keep='first').copy()
    
    # Prepare survival data
    # Duration: membership_years (how long they've been a customer)
    # Event: churned (1 = churned, 0 = still active/censored)
    durations = customers["membership_years"].values
    events = (customers["churned"] == "Yes").astype(int).values
    
    # Fit Kaplan-Meier model
    kmf = KaplanMeierFitter()
    kmf.fit(durations, event_observed=events, label="Overall Survival")
    
    # Calculate Concordance Index
    # For KM, we use the predicted median survival time as the risk score
    # Higher duration = lower risk, so we negate for concordance
    # C-index measures how well the model discriminates between subjects
    try:
        c_index = concordance_index(durations, -durations, events)
    except Exception:
        c_index = None
    
    # Extract survival function data
    survival_data = kmf.survival_function_
    timeline = survival_data.index.values
    survival_prob = survival_data["Overall Survival"].values
    
    # Get confidence intervals
    ci = kmf.confidence_interval_survival_function_
    ci_lower = ci.iloc[:, 0].values
    ci_upper = ci.iloc[:, 1].values
    
    # Create Plotly figure
    fig = go.Figure()
    
    # Add confidence interval as filled area
    fig.add_trace(go.Scatter(
        x=np.concatenate([timeline, timeline[::-1]]),
        y=np.concatenate([ci_upper, ci_lower[::-1]]),
        fill='toself',
        fillcolor='rgba(0, 128, 128, 0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        hoverinfo='skip',
        showlegend=False,
        name='95% CI',
    ))
    
    # Add survival curve
    fig.add_trace(go.Scatter(
        x=timeline,
        y=survival_prob,
        mode='lines',
        name='Not-Churned Probability',
        line=dict(color='#008080', width=2),
        hovertemplate='Year %{x:.1f}<br>Not-Churned: %{y:.1%}<extra></extra>',
    ))
    
    # Add censoring tick marks (small vertical bars for censored observations)
    # Censored = event did not occur (churned == "No")
    censored_durations = durations[events == 0]
    if len(censored_durations) > 0:
        # Get survival probability at each censored time point
        censored_probs = []
        for t in censored_durations:
            # Find the survival probability at this time
            idx = np.searchsorted(timeline, t, side='right') - 1
            idx = max(0, min(idx, len(survival_prob) - 1))
            censored_probs.append(survival_prob[idx])
        
        # Add tick marks as short vertical lines
        tick_height = 0.02  # Height of tick marks
        for t, prob in zip(censored_durations, censored_probs):
            fig.add_trace(go.Scatter(
                x=[t, t],
                y=[prob - tick_height/2, prob + tick_height/2],
                mode='lines',
                line=dict(color='black', width=1.5),
                showlegend=False,
                hoverinfo='skip',
            ))
    
    # Add median survival line if it exists
    median_survival = kmf.median_survival_time_
    if not np.isinf(median_survival) and not np.isnan(median_survival):
        fig.add_hline(
            y=0.5,
            line_dash="dash",
            line_color="gray",
            annotation_text=f"Median: {median_survival:.1f} years",
            annotation_position="right",
        )
        fig.add_vline(
            x=median_survival,
            line_dash="dash",
            line_color="gray",
        )
    
    # Build metrics dictionary
    metrics = {
        'concordance_index': c_index,
        'median_survival_time': median_survival if not np.isinf(median_survival) and not np.isnan(median_survival) else None,
        'n_customers': len(customers),
        'n_events': int(events.sum()),
        'n_censored': int((events == 0).sum()),
    }
    
    # Update layout
    title_text = "Overall Kaplan-Meier Curve"
    if c_index is not None:
        title_text += f" (C-index: {c_index:.3f})"
    
    fig.update_layout(
        title=title_text,
        xaxis_title="Membership Duration (Years)",
        yaxis_title="Not-Churned Probability (%)",
        yaxis=dict(range=[0, 1.05], tickformat='.0%'),
        xaxis=dict(range=[0, max(timeline) * 1.05]),
        height=400,
        hovermode='x unified',
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="right",
            x=0.99,
        ),
    )
    
    return fig, metrics


def create_survival_curve_by_category(df: pd.DataFrame) -> tuple[go.Figure, dict]:
    """Create Kaplan-Meier survival curves segmented by product category.
    
    Uses membership_years as the duration and churned as the event,
    grouped by the customer's most frequent product category.
    
    Args:
        df: DataFrame with customer data.
        
    Returns:
        Tuple of (Plotly figure with survival curves for each category, dict with metrics).
    """
    # Get unique customers (latest transaction per customer)
    df_sorted = df.sort_values('transaction_date', ascending=False)
    customers = df_sorted.drop_duplicates(subset=["customer_id"], keep='first').copy()
    
    # Determine each customer's primary product category (most frequent)
    category_counts = df.groupby(['customer_id', 'product_category']).size().reset_index(name='count')
    primary_category = category_counts.loc[
        category_counts.groupby('customer_id')['count'].idxmax()
    ][['customer_id', 'product_category']]
    primary_category.columns = ['customer_id', 'primary_category']
    
    # Merge with customer data
    customers = customers.merge(primary_category, on='customer_id', how='left')
    
    # Define colors for categories
    category_colors = {
        'Electronics': '#1f77b4',
        'Clothing': '#ff7f0e',
        'Groceries': '#2ca02c',
        'Beauty & Health': '#d62728',
        'Sports & Outdoors': '#9467bd',
        'Books & Media': '#8c564b',
        'Home & Garden': '#e377c2',
    }
    
    # Create figure
    fig = go.Figure()
    
    # Get unique categories
    categories = sorted(customers['primary_category'].dropna().unique())
    
    kmf = KaplanMeierFitter()
    
    # Store category metrics for output
    category_metrics = {}
    
    for category in categories:
        cat_data = customers[customers['primary_category'] == category]
        
        if len(cat_data) < 10:  # Skip categories with too few customers
            continue
            
        durations = cat_data["membership_years"].values
        events = (cat_data["churned"] == "Yes").astype(int).values
        
        # Calculate concordance index for this category
        try:
            c_index = concordance_index(durations, -durations, events)
        except Exception:
            c_index = None
        
        # Store category metrics
        category_metrics[category] = {
            'n_customers': len(cat_data),
            'n_events': int(events.sum()),
            'n_censored': int((events == 0).sum()),
            'concordance_index': c_index,
        }
        
        # Fit model for this category
        kmf.fit(durations, event_observed=events, label=category)
        
        # Extract survival function
        survival_data = kmf.survival_function_
        timeline = survival_data.index.values
        survival_prob = survival_data[category].values
        
        # Get confidence intervals
        ci = kmf.confidence_interval_survival_function_
        ci_lower = ci.iloc[:, 0].values
        ci_upper = ci.iloc[:, 1].values
        
        # Get color
        color = category_colors.get(category, '#888888')
        
        # Convert hex color to rgba for transparency
        # Parse hex color
        hex_color = color.lstrip('#')
        r, g, b = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        fill_color = f'rgba({r}, {g}, {b}, 0.15)'
        
        # Add confidence interval as filled area
        fig.add_trace(go.Scatter(
            x=np.concatenate([timeline, timeline[::-1]]),
            y=np.concatenate([ci_upper, ci_lower[::-1]]),
            fill='toself',
            fillcolor=fill_color,
            line=dict(color='rgba(255,255,255,0)'),
            hoverinfo='skip',
            showlegend=False,
            name=f'{category} 95% CI',
        ))
        
        # Add survival curve
        fig.add_trace(go.Scatter(
            x=timeline,
            y=survival_prob,
            mode='lines',
            name=category,
            line=dict(color=color, width=2),
            hovertemplate=f'{category}<br>Year %{{x:.1f}}<br>Survival: %{{y:.1%}}<extra></extra>',
        ))
        
        # Add censoring tick marks (small vertical bars for censored observations)
        censored_durations = durations[events == 0]
        if len(censored_durations) > 0:
            # Get survival probability at each censored time point
            censored_probs = []
            for t in censored_durations:
                idx = np.searchsorted(timeline, t, side='right') - 1
                idx = max(0, min(idx, len(survival_prob) - 1))
                censored_probs.append(survival_prob[idx])
            
            # Add tick marks as short vertical lines
            tick_height = 0.02
            for t, prob in zip(censored_durations, censored_probs):
                fig.add_trace(go.Scatter(
                    x=[t, t],
                    y=[prob - tick_height/2, prob + tick_height/2],
                    mode='lines',
                    line=dict(color='black', width=1.5),
                    showlegend=False,
                    hoverinfo='skip',
                ))
    
    # Perform multivariate log-rank test to compare all categories
    # Filter to only include customers in categories we actually analyzed
    analyzed_categories = list(category_metrics.keys())
    customers_analyzed = customers[customers['primary_category'].isin(analyzed_categories)].copy()
    
    logrank_results = None
    pairwise_results = None
    
    if len(analyzed_categories) >= 2 and len(customers_analyzed) > 0:
        try:
            # Multivariate log-rank test (tests if any difference exists)
            durations_all = customers_analyzed["membership_years"].values
            events_all = (customers_analyzed["churned"] == "Yes").astype(int).values
            groups_all = customers_analyzed["primary_category"].values
            
            logrank_result = multivariate_logrank_test(
                durations_all, groups_all, events_all
            )
            logrank_results = {
                'test_statistic': float(logrank_result.test_statistic),
                'p_value': float(logrank_result.p_value),
                'degrees_of_freedom': len(analyzed_categories) - 1,
            }
        except Exception as e:
            logrank_results = {'error': str(e)}
        
        # Pairwise log-rank tests between each pair of categories
        try:
            from itertools import combinations
            from lifelines.statistics import logrank_test
            
            pairwise_results = {}
            for cat1, cat2 in combinations(analyzed_categories, 2):
                data1 = customers_analyzed[customers_analyzed['primary_category'] == cat1]
                data2 = customers_analyzed[customers_analyzed['primary_category'] == cat2]
                
                dur1 = data1["membership_years"].values
                evt1 = (data1["churned"] == "Yes").astype(int).values
                dur2 = data2["membership_years"].values
                evt2 = (data2["churned"] == "Yes").astype(int).values
                
                result = logrank_test(dur1, dur2, event_observed_A=evt1, event_observed_B=evt2)
                pairwise_results[f"{cat1} vs {cat2}"] = float(result.p_value)
        except Exception as e:
            pairwise_results = {'error': str(e)}
    
    # Build overall metrics dictionary
    metrics = {
        'category_metrics': category_metrics,
        'logrank_test': logrank_results,
        'pairwise_logrank': pairwise_results,
        'n_categories': len(analyzed_categories),
        'categories_analyzed': analyzed_categories,
    }
    
    # Update layout with log-rank p-value in title if available
    title_text = "Kaplan-Meier Curves by Product Category"
    if logrank_results and 'p_value' in logrank_results:
        p_val = logrank_results['p_value']
        if p_val < 0.001:
            title_text += " (Log-rank p < 0.001)"
        else:
            title_text += f" (Log-rank p = {p_val:.3f})"
    
    # Update layout
    fig.update_layout(
        title=title_text,
        xaxis_title="Membership Duration (Years)",
        yaxis_title="Not-Churned Probability (%)",
        yaxis=dict(range=[0, 1.05], tickformat='.0%'),
        height=400,
        hovermode='x unified',
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=1.02,
        ),
    )
    
    return fig, metrics


# --- Cox Proportional Hazards Regression ---

# Default features for Cox model
DEFAULT_COX_FEATURES = [
    "age",
    "membership_years",  # Will be used as duration, not a covariate
    "avg_purchase_value",
    "purchase_frequency",
    "total_transactions",
    "customer_support_calls",
    "total_discounts_received",
    "avg_discount_used",
    "online_purchases",
    "in_store_purchases",
]


def prepare_cox_data(
    df: pd.DataFrame,
    features: List[str],
    duration_col: str = "membership_years",
    event_col: str = "churned",
) -> Tuple[pd.DataFrame, List[str]]:
    """Prepare data for Cox Proportional Hazards regression.
    
    Args:
        df: DataFrame with customer transaction data
        features: List of feature columns to include as covariates
        duration_col: Column name for duration/time-to-event
        event_col: Column name for event indicator
    
    Returns:
        Tuple of (prepared DataFrame, list of feature names used)
    """
    # Get unique customers (one row per customer)
    df_sorted = df.sort_values('transaction_date', ascending=False)
    customers = df_sorted.drop_duplicates(subset=["customer_id"], keep='first').copy()
    
    # Prepare event column (1 = churned, 0 = censored)
    customers["event"] = (customers[event_col] == "Yes").astype(int)
    
    # Prepare duration column
    customers["duration"] = customers[duration_col].copy()
    
    # Filter features that exist and are valid
    valid_features = []
    for feat in features:
        if feat in customers.columns and feat not in [duration_col, event_col, "event", "duration"]:
            valid_features.append(feat)
    
    # Select columns for Cox model
    cox_cols = ["duration", "event"] + valid_features
    cox_data = customers[cox_cols].copy()
    
    # Handle categorical features by encoding them
    categorical_cols = cox_data[valid_features].select_dtypes(include=['object']).columns.tolist()
    
    for col in categorical_cols:
        # One-hot encode, dropping first to avoid multicollinearity
        dummies = pd.get_dummies(cox_data[col], prefix=col, drop_first=True)
        cox_data = pd.concat([cox_data.drop(col, axis=1), dummies], axis=1)
        # Update valid_features list
        valid_features.remove(col)
        valid_features.extend(dummies.columns.tolist())
    
    # Handle missing values
    cox_data = cox_data.dropna()
    
    # Ensure duration > 0 (required for Cox model)
    cox_data = cox_data[cox_data["duration"] > 0]
    
    return cox_data, valid_features


def fit_cox_model(
    cox_data: pd.DataFrame,
    penalizer: float = 0.01,
) -> Tuple[CoxPHFitter, Dict]:
    """Fit a Cox Proportional Hazards model.
    
    Args:
        cox_data: Prepared DataFrame from prepare_cox_data
        penalizer: L2 regularization penalty (helps with convergence)
    
    Returns:
        Tuple of (fitted CoxPHFitter model, dict with model metrics)
    """
    cph = CoxPHFitter(penalizer=penalizer)
    
    try:
        cph.fit(cox_data, duration_col="duration", event_col="event")
        
        # Calculate concordance index
        c_index = cph.concordance_index_
        
        # Get log-likelihood metrics
        log_likelihood = cph.log_likelihood_
        
        metrics = {
            "concordance_index": c_index,
            "log_likelihood": log_likelihood,
            "n_observations": len(cox_data),
            "n_events": int(cox_data["event"].sum()),
            "converged": True,
        }
        
    except Exception as e:
        metrics = {
            "error": str(e),
            "converged": False,
        }
        
    return cph, metrics


def get_cox_summary(cph: CoxPHFitter) -> pd.DataFrame:
    """Get a summary DataFrame of Cox model coefficients.
    
    Args:
        cph: Fitted CoxPHFitter model
    
    Returns:
        DataFrame with coefficient summary including hazard ratios
    """
    summary = cph.summary.copy()
    
    # Add interpretation columns
    summary["hazard_ratio"] = summary["exp(coef)"]
    summary["effect"] = summary["coef"].apply(
        lambda x: "Increases Churn Risk" if x > 0 else "Decreases Churn Risk"
    )
    summary["significant"] = summary["p"] < 0.05
    
    # Round for display
    for col in ["coef", "exp(coef)", "se(coef)", "coef lower 95%", "coef upper 95%", 
                "exp(coef) lower 95%", "exp(coef) upper 95%", "hazard_ratio"]:
        if col in summary.columns:
            summary[col] = summary[col].round(4)
    
    summary["p"] = summary["p"].apply(lambda x: f"{x:.4f}" if x >= 0.0001 else "<0.0001")
    
    return summary


def create_hazard_ratio_plot(
    cph: CoxPHFitter,
    title: str = "Hazard Ratios (Cox Regression)",
    top_n: Optional[int] = 15,
) -> go.Figure:
    """Create a forest plot of hazard ratios from Cox model.
    
    Hazard ratios show how each feature affects the risk of churn:
    - HR > 1: Feature increases churn risk
    - HR < 1: Feature decreases churn risk  
    - HR = 1: No effect
    
    Args:
        cph: Fitted CoxPHFitter model
        title: Plot title
        top_n: Limit to top N most significant features (None for all)
    
    Returns:
        Plotly Figure object
    """
    summary = cph.summary.copy()
    
    # Sort by absolute coefficient (most impactful)
    summary["abs_coef"] = summary["coef"].abs()
    summary = summary.sort_values("abs_coef", ascending=True)
    
    if top_n and len(summary) > top_n:
        summary = summary.tail(top_n)
    
    # Get data for plotting
    features = summary.index.tolist()
    hazard_ratios = summary["exp(coef)"].values
    ci_lower = summary["exp(coef) lower 95%"].values
    ci_upper = summary["exp(coef) upper 95%"].values
    p_values = summary["p"].values
    
    # Create colors based on effect direction and significance
    colors = []
    for i, (hr, p) in enumerate(zip(hazard_ratios, p_values)):
        is_sig = float(p) < 0.05 if isinstance(p, (int, float)) else float(p.replace("<", "")) < 0.05
        if hr > 1:
            colors.append("rgba(220, 60, 60, 0.8)" if is_sig else "rgba(220, 60, 60, 0.3)")
        else:
            colors.append("rgba(60, 160, 60, 0.8)" if is_sig else "rgba(60, 160, 60, 0.3)")
    
    fig = go.Figure()
    
    # Add error bars (confidence intervals)
    fig.add_trace(go.Scatter(
        x=hazard_ratios,
        y=features,
        mode="markers",
        marker=dict(size=12, color=colors, symbol="diamond"),
        error_x=dict(
            type="data",
            symmetric=False,
            array=ci_upper - hazard_ratios,
            arrayminus=hazard_ratios - ci_lower,
            color="gray",
            thickness=1.5,
            width=4,
        ),
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Hazard Ratio: %{x:.3f}<br>"
            "95% CI: [%{customdata[0]:.3f}, %{customdata[1]:.3f}]<br>"
            "p-value: %{customdata[2]}<extra></extra>"
        ),
        customdata=list(zip(ci_lower, ci_upper, p_values)),
    ))
    
    # Add reference line at HR = 1 (no effect)
    fig.add_vline(x=1, line_dash="dash", line_color="black", line_width=2)
    
    # Add annotation for reference line
    fig.add_annotation(
        x=1, y=-0.5, text="No Effect (HR=1)",
        showarrow=False, yref="paper", font=dict(size=10)
    )
    
    fig.update_layout(
        title=title,
        xaxis_title="Hazard Ratio (log scale)",
        yaxis_title="Feature",
        xaxis=dict(type="log", dtick=0.30103),  # Log scale with nice tick marks
        height=max(400, len(features) * 25),
        showlegend=False,
        margin=dict(l=200),
    )
    
    return fig


def create_coefficient_plot(
    cph: CoxPHFitter,
    title: str = "Cox Regression Coefficients",
    top_n: Optional[int] = 15,
) -> go.Figure:
    """Create a bar chart of Cox model coefficients.
    
    Positive coefficients increase churn risk, negative decrease it.
    
    Args:
        cph: Fitted CoxPHFitter model
        title: Plot title
        top_n: Limit to top N most impactful features (None for all)
    
    Returns:
        Plotly Figure object
    """
    summary = cph.summary.copy()
    
    # Sort by absolute coefficient
    summary["abs_coef"] = summary["coef"].abs()
    summary = summary.sort_values("abs_coef", ascending=True)
    
    if top_n and len(summary) > top_n:
        summary = summary.tail(top_n)
    
    features = summary.index.tolist()
    coefficients = summary["coef"].values
    p_values = summary["p"].values
    
    # Create colors based on direction and significance
    colors = []
    for coef, p in zip(coefficients, p_values):
        try:
            is_sig = float(p) < 0.05 if isinstance(p, (int, float)) else float(str(p).replace("<", "")) < 0.05
        except:
            is_sig = False
        if coef > 0:
            colors.append("#DC3C3C" if is_sig else "#FFAAAA")  # Red for risk increase
        else:
            colors.append("#3CA03C" if is_sig else "#AAFFAA")  # Green for risk decrease
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=coefficients,
        y=features,
        orientation="h",
        marker_color=colors,
        text=[f"{c:.3f}" for c in coefficients],
        textposition="outside",
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Coefficient: %{x:.4f}<br>"
            "p-value: %{customdata}<extra></extra>"
        ),
        customdata=p_values,
    ))
    
    # Add reference line at 0
    fig.add_vline(x=0, line_color="black", line_width=2)
    
    fig.update_layout(
        title=title,
        xaxis_title="Coefficient (log hazard)",
        yaxis_title="Feature",
        height=max(400, len(features) * 25),
        showlegend=False,
        margin=dict(l=200),
    )
    
    return fig


def create_survival_function_plot(
    cph: CoxPHFitter,
    cox_data: pd.DataFrame,
    title: str = "Predicted Survival Curves",
    n_samples: int = 5,
) -> go.Figure:
    """Create survival function plots for sample individuals.
    
    Args:
        cph: Fitted CoxPHFitter model
        cox_data: Data used to fit the model
        title: Plot title
        n_samples: Number of sample survival curves to show
    
    Returns:
        Plotly Figure object
    """
    fig = go.Figure()
    
    # Get baseline survival function
    baseline_survival = cph.baseline_survival_
    
    # Add baseline survival curve
    fig.add_trace(go.Scatter(
        x=baseline_survival.index,
        y=baseline_survival.values.flatten(),
        mode="lines",
        name="Baseline (Average)",
        line=dict(color="black", width=2, dash="dash"),
    ))
    
    # Sample some individuals for individual curves
    if len(cox_data) > n_samples:
        sample_indices = np.random.choice(cox_data.index, n_samples, replace=False)
        sample_data = cox_data.loc[sample_indices]
    else:
        sample_data = cox_data
    
    colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4", "#FFEAA7"]
    
    for i, (idx, row) in enumerate(sample_data.iterrows()):
        # Get covariates (exclude duration and event)
        covariates = row.drop(["duration", "event"]).to_frame().T
        
        # Predict survival function for this individual
        survival_func = cph.predict_survival_function(covariates)
        
        fig.add_trace(go.Scatter(
            x=survival_func.index,
            y=survival_func.values.flatten(),
            mode="lines",
            name=f"Customer {i+1}",
            line=dict(color=colors[i % len(colors)], width=1.5),
        ))
    
    fig.update_layout(
        title=title,
        xaxis_title="Time (Years)",
        yaxis_title="Survival Probability",
        yaxis=dict(range=[0, 1.05], tickformat='.0%'),
        height=400,
        hovermode='x unified',
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="right",
            x=0.99,
        ),
    )
    
    return fig


def get_significant_features(
    cph: CoxPHFitter,
    alpha: float = 0.05,
) -> Dict[str, List[Dict]]:
    """Get lists of significant features that increase or decrease churn risk.
    
    Args:
        cph: Fitted CoxPHFitter model
        alpha: Significance level
    
    Returns:
        Dict with 'risk_increasers' and 'risk_decreasers' lists
    """
    summary = cph.summary.copy()
    
    risk_increasers = []
    risk_decreasers = []
    
    for feature in summary.index:
        row = summary.loc[feature]
        p_val = row["p"]
        
        # Check significance
        try:
            is_sig = float(p_val) < alpha if isinstance(p_val, (int, float)) else float(str(p_val).replace("<", "")) < alpha
        except:
            is_sig = False
        
        if not is_sig:
            continue
        
        coef = row["coef"]
        hr = row["exp(coef)"]
        
        feature_info = {
            "feature": feature,
            "hazard_ratio": round(hr, 3),
            "coefficient": round(coef, 4),
            "p_value": p_val,
            "ci_lower": round(row["exp(coef) lower 95%"], 3),
            "ci_upper": round(row["exp(coef) upper 95%"], 3),
        }
        
        if coef > 0:
            risk_increasers.append(feature_info)
        else:
            risk_decreasers.append(feature_info)
    
    # Sort by absolute coefficient (most impactful first)
    risk_increasers.sort(key=lambda x: abs(x["coefficient"]), reverse=True)
    risk_decreasers.sort(key=lambda x: abs(x["coefficient"]), reverse=True)
    
    return {
        "risk_increasers": risk_increasers,
        "risk_decreasers": risk_decreasers,
    }
