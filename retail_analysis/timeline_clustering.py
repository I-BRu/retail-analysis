"""Timeline clustering module using tslearn TimeSeriesKMeans."""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from tslearn.clustering import TimeSeriesKMeans
from tslearn.preprocessing import TimeSeriesScalerMeanVariance
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import silhouette_score, normalized_mutual_info_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from scipy.stats import f_oneway


def build_customer_timelines_multivariate(
    df: pd.DataFrame,
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    n_periods: int = 12,
) -> tuple[np.ndarray, pd.DataFrame, list[str], list[str]]:
    """Build customer timelines based on multiple features aggregated by month.
    
    Numeric features are summed per period. Categorical features are frequency-encoded
    (count of transactions per category value per period).
    
    Args:
        df: DataFrame with transaction data.
        numeric_features: List of numeric features to sum. Defaults to quantity, unit_price, discount_applied.
        categorical_features: List of categorical features to frequency-encode. 
                              Defaults to product_category, payment_method.
        n_periods: Number of time periods (months) to use.
        
    Returns:
        Tuple of (timeline array of shape (n_customers, n_periods, n_features), 
                  customer info DataFrame, list of period labels, list of feature names).
    """
    # Use defaults only if None is passed (empty list means user wants no features of that type)
    if numeric_features is None:
        numeric_features = ['quantity', 'unit_price', 'discount_applied', 'days_since_last_purchase']
    
    if categorical_features is None:
        categorical_features = ['product_category', 'payment_method']
    
    # Parse transaction dates
    df = df.copy()
    df['transaction_date'] = pd.to_datetime(df['transaction_date'])
    
    # Create year-month period
    df['year_month'] = df['transaction_date'].dt.to_period('M')
    
    # Get the range of periods
    all_periods = sorted(df['year_month'].unique())
    
    # Use the last n_periods
    if len(all_periods) > n_periods:
        periods_to_use = all_periods[-n_periods:]
    else:
        periods_to_use = all_periods
        n_periods = len(periods_to_use)
    
    # Filter to selected periods
    df_filtered = df[df['year_month'].isin(periods_to_use)]
    
    # Build pivot tables for numeric features
    # Use sum for most features, but mean for days_since_last_purchase
    pivot_dfs = []
    feature_names = []
    
    # Features that should use mean aggregation instead of sum
    mean_agg_features = {'days_since_last_purchase'}
    
    for feature in numeric_features:
        if feature in mean_agg_features:
            agg_df = df_filtered.groupby(['customer_id', 'year_month'])[feature].mean().reset_index()
        else:
            agg_df = df_filtered.groupby(['customer_id', 'year_month'])[feature].sum().reset_index()
        pivot_df = agg_df.pivot(index='customer_id', columns='year_month', values=feature)
        pivot_df = pivot_df.reindex(columns=periods_to_use)
        pivot_df = pivot_df.fillna(0)
        pivot_dfs.append(pivot_df)
        feature_names.append(feature)
    
    # Build pivot tables for categorical features (frequency encoding)
    # First, get all unique customers if we don't have any numeric features yet
    if len(pivot_dfs) == 0:
        # Get all unique customers from the filtered data
        all_customers = sorted(df_filtered['customer_id'].unique())
    else:
        all_customers = pivot_dfs[0].index
    
    for cat_feature in categorical_features:
        # Get unique categories
        categories = sorted(df_filtered[cat_feature].dropna().unique())
        
        for category in categories:
            # Count transactions for this category per customer per period
            cat_mask = df_filtered[cat_feature] == category
            cat_df = df_filtered[cat_mask]
            
            agg_df = cat_df.groupby(['customer_id', 'year_month']).size().reset_index(name='count')
            pivot_df = agg_df.pivot(index='customer_id', columns='year_month', values='count')
            pivot_df = pivot_df.reindex(columns=periods_to_use)
            pivot_df = pivot_df.fillna(0)
            
            # Ensure all customers are present
            pivot_df = pivot_df.reindex(all_customers, fill_value=0)
            
            pivot_dfs.append(pivot_df)
            feature_names.append(f"{cat_feature}_{category}")
    
    # Get common customer index
    customer_ids = pivot_dfs[0].index
    
    # Stack features to create (n_customers, n_periods, n_features) array
    n_customers = len(customer_ids)
    n_features = len(pivot_dfs)
    timelines = np.zeros((n_customers, n_periods, n_features))
    
    for feat_idx, pivot_df in enumerate(pivot_dfs):
        timelines[:, :, feat_idx] = pivot_df.values
    
    # Get customer info for later analysis (use LAST transaction for correct churn status)
    df_sorted = df.sort_values('transaction_date', ascending=False)
    customer_info = df_sorted.drop_duplicates(subset=['customer_id'], keep='first').set_index('customer_id')
    customer_info = customer_info.loc[customer_ids]
    
    period_labels = [str(p) for p in periods_to_use]
    
    return timelines, customer_info.reset_index(), period_labels, feature_names


def apply_pca_to_timelines(
    timelines: np.ndarray,
    n_components: int = 1,
) -> tuple[np.ndarray, PCA, float, int]:
    """Apply PCA to reduce multivariate timelines to a single component per time step.
    
    Args:
        timelines: Array of shape (n_customers, n_periods, n_features).
        n_components: Number of PCA components to keep.
        
    Returns:
        Tuple of (reduced timelines of shape (n_customers, n_periods, n_components),
                  fitted PCA model, explained variance ratio, actual n_components used).
    """
    n_customers, n_periods, n_features = timelines.shape
    
    # Number of samples after flattening
    n_samples = n_customers * n_periods
    
    # PCA max components is limited by min(n_samples, n_features)
    max_components = min(n_samples, n_features)
    actual_n_components = max(1, min(n_components, max_components))
    
    # Reshape to (n_customers * n_periods, n_features) for PCA
    timelines_flat = timelines.reshape(-1, n_features)
    
    # Standardize features before PCA
    scaler = StandardScaler()
    timelines_scaled = scaler.fit_transform(timelines_flat)
    
    # Apply PCA with adjusted n_components
    pca = PCA(n_components=actual_n_components)
    timelines_pca = pca.fit_transform(timelines_scaled)
    
    # Reshape back to (n_customers, n_periods, actual_n_components)
    timelines_reduced = timelines_pca.reshape(n_customers, n_periods, actual_n_components)
    
    # Total explained variance
    explained_variance = pca.explained_variance_ratio_.sum()
    
    return timelines_reduced, pca, explained_variance, actual_n_components


def cluster_timelines(
    timelines: np.ndarray,
    n_clusters: int = 4,
    max_iter: int = 10,
    random_state: int = 42,
    metric: str = "dtw",
) -> tuple[np.ndarray, TimeSeriesKMeans, np.ndarray]:
    """Cluster customer timelines using TimeSeriesKMeans.
    
    Args:
        timelines: Array of shape (n_customers, n_periods, 1).
        n_clusters: Number of clusters.
        max_iter: Maximum iterations for k-means.
        random_state: Random seed for reproducibility.
        metric: Distance metric - "dtw", "softdtw", or "euclidean".
        
    Returns:
        Tuple of (cluster labels, fitted model, scaled timelines).
    """
    # Scale the timelines
    scaler = TimeSeriesScalerMeanVariance()
    timelines_scaled = scaler.fit_transform(timelines)
    
    # Replace NaN/inf values that may arise from constant series
    timelines_scaled = np.nan_to_num(timelines_scaled, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Fit TimeSeriesKMeans
    model = TimeSeriesKMeans(
        n_clusters=n_clusters,
        max_iter=max_iter,
        metric=metric,
        random_state=random_state,
        n_jobs=-1,
    )
    labels = model.fit_predict(timelines_scaled)
    
    return labels, model, timelines_scaled


def evaluate_clustering(
    timelines: np.ndarray,
    labels: np.ndarray,
    true_labels: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate clustering quality using internal and external metrics.
    
    Args:
        timelines: Array of shape (n_customers, n_periods, n_features).
        labels: Predicted cluster labels.
        true_labels: Optional ground truth labels (e.g., archetypes) for NMI.
        
    Returns:
        Dictionary with evaluation metrics.
    """
    metrics = {}
    
    # Flatten timelines for sklearn metrics
    n_customers = timelines.shape[0]
    timelines_flat = timelines.reshape(n_customers, -1)
    
    # Silhouette Score (internal metric, no ground truth needed)
    # Range: -1 to 1, higher is better
    try:
        silhouette = silhouette_score(timelines_flat, labels)
        metrics['silhouette_score'] = silhouette
    except Exception:
        metrics['silhouette_score'] = None
    
    # Normalized Mutual Information (external metric, requires ground truth)
    # Range: 0 to 1, higher is better
    if true_labels is not None:
        try:
            # Encode string labels if needed
            if true_labels.dtype == object:
                le = LabelEncoder()
                true_labels_encoded = le.fit_transform(true_labels)
            else:
                true_labels_encoded = true_labels
            
            nmi = normalized_mutual_info_score(true_labels_encoded, labels)
            metrics['nmi_score'] = nmi
        except Exception:
            metrics['nmi_score'] = None
    else:
        metrics['nmi_score'] = None
    
    return metrics


def compute_feature_importance_anova(
    timelines: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """Compute feature importance using ANOVA F-statistic.
    
    Higher F-statistic means the feature varies more between clusters than within,
    making it more discriminative for clustering.
    
    Args:
        timelines: Array of shape (n_customers, n_periods, n_features).
        labels: Cluster labels.
        feature_names: Names of features.
        
    Returns:
        DataFrame with feature names, F-statistics, and p-values sorted by importance.
    """
    n_customers, n_periods, n_features = timelines.shape
    
    results = []
    unique_labels = np.unique(labels)
    
    for f_idx, f_name in enumerate(feature_names):
        # Get mean feature value across time for each customer
        feature_vals = timelines[:, :, f_idx].mean(axis=1)
        
        # Group by cluster
        groups = [feature_vals[labels == c] for c in unique_labels]
        
        # ANOVA F-test
        try:
            f_stat, p_val = f_oneway(*groups)
            if np.isnan(f_stat):
                f_stat = 0.0
                p_val = 1.0
        except Exception:
            f_stat = 0.0
            p_val = 1.0
        
        results.append({
            'feature': f_name,
            'f_statistic': f_stat,
            'p_value': p_val,
        })
    
    df = pd.DataFrame(results)
    df = df.sort_values('f_statistic', ascending=False).reset_index(drop=True)
    df['rank'] = range(1, len(df) + 1)
    return df


def compute_feature_importance_variance_ratio(
    timelines: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """Compute feature importance using between/within cluster variance ratio.
    
    Higher ratio means better cluster separation for that feature.
    
    Args:
        timelines: Array of shape (n_customers, n_periods, n_features).
        labels: Cluster labels.
        feature_names: Names of features.
        
    Returns:
        DataFrame with feature names and variance ratios sorted by importance.
    """
    n_customers, n_periods, n_features = timelines.shape
    
    results = []
    unique_labels = np.unique(labels)
    
    for f_idx, f_name in enumerate(feature_names):
        # Get mean feature value across time for each customer
        feature_vals = timelines[:, :, f_idx].mean(axis=1)
        
        # Overall mean
        overall_mean = feature_vals.mean()
        
        # Between-cluster variance
        between_var = 0
        within_var = 0
        
        for c in unique_labels:
            cluster_vals = feature_vals[labels == c]
            cluster_mean = cluster_vals.mean()
            n_c = len(cluster_vals)
            
            # Between: weighted squared distance from cluster mean to overall mean
            between_var += n_c * (cluster_mean - overall_mean) ** 2
            
            # Within: sum of squared distances from points to cluster mean
            within_var += ((cluster_vals - cluster_mean) ** 2).sum()
        
        # Variance ratio (avoid division by zero)
        if within_var > 0:
            variance_ratio = between_var / within_var
        else:
            variance_ratio = 0.0
        
        results.append({
            'feature': f_name,
            'between_variance': between_var,
            'within_variance': within_var,
            'variance_ratio': variance_ratio,
        })
    
    df = pd.DataFrame(results)
    df = df.sort_values('variance_ratio', ascending=False).reset_index(drop=True)
    df['rank'] = range(1, len(df) + 1)
    return df


def compute_feature_importance_mutual_info(
    timelines: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """Compute feature importance using mutual information with cluster labels.
    
    Higher MI means knowing the feature reduces uncertainty about cluster membership.
    
    Args:
        timelines: Array of shape (n_customers, n_periods, n_features).
        labels: Cluster labels.
        feature_names: Names of features.
        
    Returns:
        DataFrame with feature names and MI scores sorted by importance.
    """
    n_customers, n_periods, n_features = timelines.shape
    
    # Create feature matrix: mean across time for each feature
    X = np.zeros((n_customers, n_features))
    for f_idx in range(n_features):
        X[:, f_idx] = timelines[:, :, f_idx].mean(axis=1)
    
    # Compute mutual information
    mi_scores = mutual_info_classif(X, labels, random_state=42)
    
    results = []
    for f_idx, f_name in enumerate(feature_names):
        results.append({
            'feature': f_name,
            'mutual_info': mi_scores[f_idx],
        })
    
    df = pd.DataFrame(results)
    df = df.sort_values('mutual_info', ascending=False).reset_index(drop=True)
    df['rank'] = range(1, len(df) + 1)
    return df


def compute_feature_importance_random_forest(
    timelines: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
    n_estimators: int = 100,
) -> pd.DataFrame:
    """Compute feature importance using Random Forest classifier.
    
    Trains a RF to predict cluster labels and extracts feature importance.
    
    Args:
        timelines: Array of shape (n_customers, n_periods, n_features).
        labels: Cluster labels.
        feature_names: Names of features.
        n_estimators: Number of trees in the forest.
        
    Returns:
        DataFrame with feature names and RF importance scores sorted by importance.
    """
    n_customers, n_periods, n_features = timelines.shape
    
    # Create feature matrix: mean across time for each feature
    X = np.zeros((n_customers, n_features))
    for f_idx in range(n_features):
        X[:, f_idx] = timelines[:, :, f_idx].mean(axis=1)
    
    # Train Random Forest
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42, n_jobs=-1)
    rf.fit(X, labels)
    
    results = []
    for f_idx, f_name in enumerate(feature_names):
        results.append({
            'feature': f_name,
            'rf_importance': rf.feature_importances_[f_idx],
        })
    
    df = pd.DataFrame(results)
    df = df.sort_values('rf_importance', ascending=False).reset_index(drop=True)
    df['rank'] = range(1, len(df) + 1)
    return df


def compute_all_feature_importance(
    timelines: np.ndarray,
    labels: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """Compute feature importance using all methods and create a combined ranking.
    
    Args:
        timelines: Array of shape (n_customers, n_periods, n_features).
        labels: Cluster labels.
        feature_names: Names of features.
        
    Returns:
        DataFrame with all importance metrics and an average rank.
    """
    # Compute each method
    anova_df = compute_feature_importance_anova(timelines, labels, feature_names)
    variance_df = compute_feature_importance_variance_ratio(timelines, labels, feature_names)
    mi_df = compute_feature_importance_mutual_info(timelines, labels, feature_names)
    rf_df = compute_feature_importance_random_forest(timelines, labels, feature_names)
    
    # Merge all results
    combined = anova_df[['feature', 'f_statistic', 'rank']].rename(columns={'rank': 'anova_rank'})
    combined = combined.merge(
        variance_df[['feature', 'variance_ratio', 'rank']].rename(columns={'rank': 'variance_rank'}),
        on='feature'
    )
    combined = combined.merge(
        mi_df[['feature', 'mutual_info', 'rank']].rename(columns={'rank': 'mi_rank'}),
        on='feature'
    )
    combined = combined.merge(
        rf_df[['feature', 'rf_importance', 'rank']].rename(columns={'rank': 'rf_rank'}),
        on='feature'
    )
    
    # Compute average rank
    combined['avg_rank'] = (
        combined['anova_rank'] + combined['variance_rank'] + 
        combined['mi_rank'] + combined['rf_rank']
    ) / 4
    
    combined = combined.sort_values('avg_rank').reset_index(drop=True)
    combined['overall_rank'] = range(1, len(combined) + 1)
    
    return combined


def create_feature_importance_plot(
    importance_df: pd.DataFrame,
    method: str = "all",
) -> go.Figure:
    """Create a bar chart showing feature importance.
    
    Args:
        importance_df: DataFrame from compute_*_importance functions.
        method: One of "anova", "variance", "mutual_info", "random_forest", or "all".
        
    Returns:
        Plotly figure with horizontal bar chart.
    """
    if method == "anova":
        value_col = 'f_statistic'
        title = "Feature Importance: ANOVA F-Statistic"
        x_label = "F-Statistic"
    elif method == "variance":
        value_col = 'variance_ratio'
        title = "Feature Importance: Variance Ratio (Between/Within)"
        x_label = "Variance Ratio"
    elif method == "mutual_info":
        value_col = 'mutual_info'
        title = "Feature Importance: Mutual Information"
        x_label = "Mutual Information"
    elif method == "random_forest":
        value_col = 'rf_importance'
        title = "Feature Importance: Random Forest"
        x_label = "Importance Score"
    else:  # "all"
        value_col = 'avg_rank'
        title = "Feature Importance: Combined Ranking (Lower = Better)"
        x_label = "Average Rank"
    
    # Sort for display
    if method == "all":
        df_sorted = importance_df.sort_values(value_col, ascending=True)
    else:
        df_sorted = importance_df.sort_values(value_col, ascending=False)
    
    # Create horizontal bar chart
    fig = go.Figure()
    
    # Color based on feature type (numeric vs categorical)
    known_numeric = ['quantity', 'unit_price', 'discount_applied', 'days_since_last_purchase']
    colors = ['#1f77b4' if (f in known_numeric or '_' not in f) else '#2ca02c' 
              for f in df_sorted['feature']]
    
    fig.add_trace(go.Bar(
        y=df_sorted['feature'],
        x=df_sorted[value_col],
        orientation='h',
        marker_color=colors,
        text=[f"{v:.3f}" for v in df_sorted[value_col]],
        textposition='outside',
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title=x_label,
        yaxis_title="Feature",
        height=max(400, len(df_sorted) * 25),
        showlegend=False,
        margin=dict(l=200),
    )
    
    # Add legend for colors
    fig.add_annotation(
        text="🔵 Numeric  🟢 Categorical",
        xref="paper", yref="paper",
        x=1, y=1.05,
        showarrow=False,
        font=dict(size=12),
    )
    
    return fig


def compute_elbow_scores(
    timelines: np.ndarray,
    k_range: list[int] | None = None,
    max_iter: int = 10,
    metric: str = "dtw",
) -> tuple[list[int], list[float], list[float]]:
    """Compute inertia and silhouette scores for different numbers of clusters.
    
    Args:
        timelines: Array of shape (n_customers, n_periods, n_features).
        k_range: List of cluster counts to try. Defaults to [2, 3, 4, 5, 6, 7, 8].
        max_iter: Maximum iterations for k-means.
        metric: Distance metric - "dtw", "softdtw", or "euclidean".
        
    Returns:
        Tuple of (k values, inertia scores, silhouette scores).
    """
    if k_range is None:
        k_range = [2, 3, 4, 5, 6, 7, 8]
    
    # Scale timelines once
    scaler = TimeSeriesScalerMeanVariance()
    timelines_scaled = scaler.fit_transform(timelines)
    timelines_scaled = np.nan_to_num(timelines_scaled, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Flatten for silhouette calculation
    n_customers = timelines_scaled.shape[0]
    timelines_flat = timelines_scaled.reshape(n_customers, -1)
    
    inertias = []
    silhouettes = []
    
    for k in k_range:
        model = TimeSeriesKMeans(
            n_clusters=k,
            max_iter=max_iter,
            metric=metric,
            random_state=42,
            n_jobs=-1,
        )
        labels = model.fit_predict(timelines_scaled)
        
        # Inertia (sum of distances to cluster centers)
        inertias.append(model.inertia_)
        
        # Silhouette score
        try:
            sil = silhouette_score(timelines_flat, labels)
            silhouettes.append(sil)
        except Exception:
            silhouettes.append(0.0)
    
    return k_range, inertias, silhouettes


def create_elbow_plot(
    k_values: list[int],
    inertias: list[float],
    silhouettes: list[float],
) -> go.Figure:
    """Create an elbow plot showing inertia and silhouette scores.
    
    Args:
        k_values: List of cluster counts.
        inertias: Inertia values for each k.
        silhouettes: Silhouette scores for each k.
        
    Returns:
        Plotly figure with dual y-axes.
    """
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    
    # Inertia (elbow curve)
    fig.add_trace(
        go.Scatter(
            x=k_values,
            y=inertias,
            mode='lines+markers',
            name='Inertia',
            line=dict(color='#1f77b4', width=2),
            marker=dict(size=8),
        ),
        secondary_y=False,
    )
    
    # Silhouette score
    fig.add_trace(
        go.Scatter(
            x=k_values,
            y=silhouettes,
            mode='lines+markers',
            name='Silhouette',
            line=dict(color='#2ca02c', width=2),
            marker=dict(size=8),
        ),
        secondary_y=True,
    )
    
    # Find best k based on silhouette
    best_k_idx = silhouettes.index(max(silhouettes))
    best_k = k_values[best_k_idx]
    
    # Add vertical line at best k
    fig.add_vline(
        x=best_k,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Best k={best_k}",
        annotation_position="top right",
    )
    
    fig.update_layout(
        title="Elbow Plot: Finding Optimal Number of Clusters",
        xaxis_title="Number of Clusters (k)",
        legend=dict(x=0.7, y=0.95),
        height=400,
    )
    
    fig.update_yaxes(title_text="Inertia", secondary_y=False, color='#1f77b4')
    fig.update_yaxes(title_text="Silhouette Score", secondary_y=True, color='#2ca02c')
    
    return fig


def create_cluster_plot(
    timelines: np.ndarray,
    labels: np.ndarray,
    model: TimeSeriesKMeans,
    period_labels: list[str] | None = None,
    y_label: str = "PCA Component 1",
    use_pca: bool = True,
) -> go.Figure:
    """Create a plot showing timeline clusters with centroids.
    
    Args:
        timelines: Timelines array (can be PCA-reduced or multivariate mean).
        labels: Cluster labels for each customer.
        model: Fitted TimeSeriesKMeans model.
        period_labels: Optional list of period labels for x-axis.
        y_label: Label for y-axis.
        use_pca: Whether PCA was used (affects title).
        
    Returns:
        Plotly figure with cluster subplots.
    """
    n_clusters = len(np.unique(labels))
    n_periods = timelines.shape[1]
    
    if period_labels is None:
        period_labels = [f"Month {i+1}" for i in range(n_periods)]
    
    # Define colors for clusters
    cluster_colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[f"Cluster {i+1} (n={np.sum(labels == i)})" for i in range(n_clusters)],
        horizontal_spacing=0.1,
        vertical_spacing=0.12,
    )
    
    for cluster_idx in range(n_clusters):
        row = cluster_idx // 2 + 1
        col = cluster_idx % 2 + 1
        
        # Get timelines in this cluster
        cluster_mask = labels == cluster_idx
        cluster_timelines = timelines[cluster_mask]
        
        color = cluster_colors[cluster_idx % len(cluster_colors)]
        
        # Plot sample of individual timelines (up to 50 for visibility)
        n_samples = min(50, len(cluster_timelines))
        sample_indices = np.random.choice(len(cluster_timelines), n_samples, replace=False)
        
        for i, idx in enumerate(sample_indices):
            timeline = cluster_timelines[idx].flatten()
            fig.add_trace(
                go.Scatter(
                    x=period_labels,
                    y=timeline,
                    mode='lines',
                    line=dict(color=color, width=0.5),
                    opacity=0.3,
                    showlegend=False,
                    hoverinfo='skip',
                ),
                row=row, col=col,
            )
        
        # Plot cluster centroid (mean of original timelines in cluster)
        centroid = cluster_timelines.mean(axis=0).flatten()
        fig.add_trace(
            go.Scatter(
                x=period_labels,
                y=centroid,
                mode='lines+markers',
                line=dict(color=color, width=3),
                marker=dict(size=6),
                name=f"Cluster {cluster_idx+1} Centroid",
                showlegend=True,
                hovertemplate='%{x}<br>Value: %{y:.2f}<extra></extra>',
            ),
            row=row, col=col,
        )
    
    # Set title based on method used
    title = "Customer Timeline Clusters (PCA Reduced)" if use_pca else "Customer Timeline Clusters (Multivariate DTW)"
    
    fig.update_layout(
        title=title,
        height=600,
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=1.02,
            xanchor="left",
            x=1.02,
        ),
    )
    
    # Update axes labels
    for i in range(1, n_clusters + 1):
        row = (i - 1) // 2 + 1
        col = (i - 1) % 2 + 1
        fig.update_xaxes(title_text="Month", row=row, col=col, tickangle=45)
        fig.update_yaxes(title_text=y_label, row=row, col=col)
    
    return fig


def create_cluster_summary_table(
    customer_info: pd.DataFrame,
    labels: np.ndarray,
) -> pd.DataFrame:
    """Create a summary table of key features by cluster.
    
    Args:
        customer_info: DataFrame with customer information.
        labels: Cluster labels for each customer.
        
    Returns:
        DataFrame with cluster summary statistics.
    """
    customer_info = customer_info.copy()
    customer_info['cluster'] = labels
    
    summaries = []
    
    for cluster_idx in sorted(customer_info['cluster'].unique()):
        cluster_data = customer_info[customer_info['cluster'] == cluster_idx]
        n_customers = len(cluster_data)
        
        summary = {
            'Cluster': f"Cluster {cluster_idx + 1}",
            'Customers': n_customers,
            '% of Total': f"{n_customers / len(customer_info) * 100:.1f}%",
        }
        
        # Age range
        if 'age' in cluster_data.columns:
            summary['Age Range'] = f"{cluster_data['age'].min():.0f}-{cluster_data['age'].max():.0f}"
            summary['Avg Age'] = f"{cluster_data['age'].mean():.1f}"
        
        # Income distribution
        if 'income_bracket' in cluster_data.columns:
            income_counts = cluster_data['income_bracket'].value_counts(normalize=True) * 100
            for income in ['High', 'Medium', 'Low']:
                if income in income_counts.index:
                    summary[f'{income} Income'] = f"{income_counts[income]:.1f}%"
                else:
                    summary[f'{income} Income'] = "0.0%"
        
        # Churn rate
        if 'churned' in cluster_data.columns:
            churn_rate = (cluster_data['churned'] == 'Yes').mean() * 100
            summary['Churn Rate'] = f"{churn_rate:.1f}%"
        
        # Loyalty program
        if 'loyalty_program' in cluster_data.columns:
            loyalty_rate = (cluster_data['loyalty_program'] == 'Yes').mean() * 100
            summary['Loyalty %'] = f"{loyalty_rate:.1f}%"
        
        # Membership years
        if 'membership_years' in cluster_data.columns:
            summary['Avg Membership (yrs)'] = f"{cluster_data['membership_years'].mean():.1f}"
        
        # Total sales
        if 'total_sales' in cluster_data.columns:
            summary['Avg Total Sales'] = f"${cluster_data['total_sales'].mean():,.0f}"
        
        # Avg purchase value
        if 'avg_purchase_value' in cluster_data.columns:
            summary['Avg Purchase Value'] = f"${cluster_data['avg_purchase_value'].mean():.2f}"
        
        # Archetype distribution (if available)
        if 'archetype' in cluster_data.columns:
            archetype_counts = cluster_data['archetype'].value_counts(normalize=True) * 100
            dominant_archetype = archetype_counts.idxmax()
            summary['Dominant Archetype'] = f"{dominant_archetype} ({archetype_counts.max():.0f}%)"
        
        summaries.append(summary)
    
    return pd.DataFrame(summaries)


def run_timeline_clustering(
    df: pd.DataFrame,
    n_clusters: int = 4,
    max_iter: int = 10,
    n_periods: int = 12,
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    use_pca: bool = True,
    n_pca_components: int = 1,
    metric: str = "dtw",
) -> tuple[go.Figure, pd.DataFrame, np.ndarray, float | None, list[str], dict[str, float], np.ndarray, int | None]:
    """Run the full timeline clustering pipeline with multivariate features.
    
    Args:
        df: DataFrame with transaction data.
        n_clusters: Number of clusters.
        max_iter: Maximum k-means iterations.
        n_periods: Number of time periods to use.
        numeric_features: List of numeric features to sum per period.
        categorical_features: List of categorical features to frequency-encode.
        use_pca: If True, apply PCA before clustering. If False, cluster multivariate directly.
        n_pca_components: Number of PCA components (only used if use_pca=True).
        metric: Distance metric - "dtw", "softdtw", or "euclidean".
        
    Returns:
        Tuple of (cluster plot figure, summary table DataFrame, cluster labels, 
                  PCA explained variance ratio (None if use_pca=False), list of feature names,
                  evaluation metrics dict, raw timelines array, actual PCA components used).
    """
    # Build multivariate timelines with numeric and frequency-encoded categorical features
    timelines, customer_info, period_labels, feature_names = build_customer_timelines_multivariate(
        df, 
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        n_periods=n_periods
    )
    
    if use_pca:
        # Apply PCA to reduce dimensionality
        timelines_for_clustering, pca_model, explained_variance, actual_pca_components = apply_pca_to_timelines(
            timelines, n_components=n_pca_components
        )
    else:
        # Use multivariate timelines directly (standardize first)
        n_customers, n_periods_actual, n_features = timelines.shape
        timelines_flat = timelines.reshape(-1, n_features)
        scaler = StandardScaler()
        timelines_scaled = scaler.fit_transform(timelines_flat)
        timelines_for_clustering = timelines_scaled.reshape(n_customers, n_periods_actual, n_features)
        explained_variance = None
        actual_pca_components = None
    
    # Cluster the timelines
    labels, model, timelines_clustered = cluster_timelines(
        timelines_for_clustering,
        n_clusters=n_clusters,
        max_iter=max_iter,
        metric=metric,
    )
    
    # Get ground truth labels (archetypes) for NMI calculation
    true_labels = None
    if 'archetype' in customer_info.columns:
        true_labels = customer_info['archetype'].values
    
    # Evaluate clustering
    eval_metrics = evaluate_clustering(
        timelines_clustered, labels, true_labels=true_labels
    )
    
    # Create visualizations
    # For multivariate, we plot the first feature or PCA component
    if use_pca:
        plot_timelines = timelines_for_clustering
        y_label = f"PCA Component 1" if actual_pca_components == 1 else "PCA Components"
    else:
        # For multivariate visualization, show mean across features (normalized)
        plot_timelines = timelines_for_clustering.mean(axis=2, keepdims=True)
        y_label = "Mean Normalized Feature"
    
    cluster_plot = create_cluster_plot(
        plot_timelines, labels, model, period_labels, y_label=y_label, use_pca=use_pca
    )
    summary_table = create_cluster_summary_table(customer_info, labels)
    
    return cluster_plot, summary_table, labels, explained_variance, feature_names, eval_metrics, timelines, actual_pca_components


def run_elbow_analysis(
    df: pd.DataFrame,
    k_range: list[int] | None = None,
    max_iter: int = 10,
    n_periods: int = 12,
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
    use_pca: bool = True,
    n_pca_components: int = 1,
    metric: str = "dtw",
) -> go.Figure:
    """Run elbow analysis to find optimal number of clusters.
    
    Args:
        df: DataFrame with transaction data.
        k_range: List of cluster counts to try. Defaults to [2, 3, 4, 5, 6, 7, 8].
        max_iter: Maximum k-means iterations.
        n_periods: Number of time periods to use.
        numeric_features: List of numeric features to sum per period.
        categorical_features: List of categorical features to frequency-encode.
        use_pca: If True, apply PCA before clustering.
        n_pca_components: Number of PCA components (only used if use_pca=True).
        metric: Distance metric - "dtw", "softdtw", or "euclidean".
        
    Returns:
        Plotly figure with elbow plot.
    """
    # Build multivariate timelines
    timelines, _, _, _ = build_customer_timelines_multivariate(
        df, 
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        n_periods=n_periods
    )
    
    if use_pca:
        # Apply PCA to reduce dimensionality
        timelines_for_analysis, _, _, _ = apply_pca_to_timelines(
            timelines, n_components=n_pca_components
        )
    else:
        # Use multivariate timelines directly (standardize first)
        n_customers, n_periods_actual, n_features = timelines.shape
        timelines_flat = timelines.reshape(-1, n_features)
        scaler = StandardScaler()
        timelines_scaled = scaler.fit_transform(timelines_flat)
        timelines_for_analysis = timelines_scaled.reshape(n_customers, n_periods_actual, n_features)
    
    # Compute elbow scores
    k_values, inertias, silhouettes = compute_elbow_scores(
        timelines_for_analysis, k_range=k_range, max_iter=max_iter, metric=metric
    )
    
    # Create elbow plot
    return create_elbow_plot(k_values, inertias, silhouettes)