"""Feature-based customer clustering module for behavioral segmentation.

This module provides functions for clustering customers based on purchase behavior
signals to identify natural segments with different characteristics and churn risks.
Uses KMeans clustering with various evaluation metrics.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.decomposition import PCA
from scipy import stats
from typing import Tuple, Dict, List, Optional


# Default features for behavioral clustering
DEFAULT_CLUSTERING_FEATURES = [
    "avg_purchase_value",
    "purchase_frequency",
    "total_transactions",
    "total_sales",
    "avg_discount_used",
    "online_purchases",
    "in_store_purchases",
    "customer_support_calls",
    "avg_items_per_transaction",
]

# Pastel colors for clusters
CLUSTER_COLORS = [
    "#FF6B6B",  # Coral red
    "#4ECDC4",  # Teal
    "#45B7D1",  # Sky blue
    "#96CEB4",  # Sage green
    "#FFEAA7",  # Soft yellow
    "#DDA0DD",  # Plum
    "#98D8C8",  # Mint
    "#F7DC6F",  # Gold
    "#BB8FCE",  # Lavender
    "#85C1E9",  # Light blue
]


def prepare_clustering_data(
    df: pd.DataFrame,
    features: List[str],
    customer_id_col: str = "customer_id",
) -> Tuple[pd.DataFrame, np.ndarray, StandardScaler]:
    """Prepare customer-level data for clustering.
    
    Aggregates transaction data to customer level and scales features.
    
    Args:
        df: DataFrame with transaction data
        features: List of feature columns to use for clustering
        customer_id_col: Column name for customer ID
    
    Returns:
        Tuple of (customer DataFrame with features, scaled feature array, fitted scaler)
    """
    # Get unique customers with their latest info
    df_sorted = df.sort_values('transaction_date', ascending=False)
    customers = df_sorted.drop_duplicates(subset=[customer_id_col], keep='first').copy()
    
    # Filter to valid features that exist
    valid_features = [f for f in features if f in customers.columns]
    
    # Select only the needed columns
    customer_data = customers[[customer_id_col] + valid_features + ['churned', 'archetype']].copy()
    
    # Handle missing values
    for feat in valid_features:
        customer_data[feat] = customer_data[feat].fillna(customer_data[feat].median())
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(customer_data[valid_features])
    
    return customer_data, X_scaled, scaler


def run_clustering(
    X_scaled: np.ndarray,
    n_clusters: int = 4,
    random_state: int = 42,
) -> Tuple[KMeans, np.ndarray]:
    """Run KMeans clustering on scaled features.
    
    Args:
        X_scaled: Scaled feature array
        n_clusters: Number of clusters
        random_state: Random seed for reproducibility
    
    Returns:
        Tuple of (fitted KMeans model, cluster labels)
    """
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10,
        max_iter=300,
    )
    labels = kmeans.fit_predict(X_scaled)
    
    return kmeans, labels


def evaluate_clustering(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    customer_data: pd.DataFrame,
    archetype_col: str = "archetype",
) -> Dict:
    """Evaluate clustering quality with multiple metrics.
    
    Args:
        X_scaled: Scaled feature array
        labels: Cluster labels
        customer_data: Customer DataFrame with archetype info
        archetype_col: Column name for archetype
    
    Returns:
        Dictionary with evaluation metrics
    """
    metrics = {}
    
    # Silhouette Score (-1 to 1, higher is better)
    # Measures how similar points are to their own cluster vs other clusters
    metrics["silhouette_score"] = silhouette_score(X_scaled, labels)
    
    # Calinski-Harabasz Index (higher is better)
    # Ratio of between-cluster dispersion to within-cluster dispersion
    metrics["calinski_harabasz_score"] = calinski_harabasz_score(X_scaled, labels)
    
    # Davies-Bouldin Index (lower is better)
    # Average similarity ratio of each cluster with its most similar cluster
    metrics["davies_bouldin_score"] = davies_bouldin_score(X_scaled, labels)
    
    # Comparison with archetypes (if available)
    if archetype_col in customer_data.columns:
        from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
        
        # Encode archetypes
        archetype_labels = LabelEncoder().fit_transform(customer_data[archetype_col].fillna("Unknown"))
        
        # NMI: Normalized Mutual Information (0 to 1, higher means more alignment)
        metrics["nmi_with_archetype"] = normalized_mutual_info_score(archetype_labels, labels)
        
        # ARI: Adjusted Rand Index (-1 to 1, 0 is random, 1 is perfect match)
        metrics["ari_with_archetype"] = adjusted_rand_score(archetype_labels, labels)
    
    # Number of clusters
    metrics["n_clusters"] = len(np.unique(labels))
    
    # Cluster sizes
    unique, counts = np.unique(labels, return_counts=True)
    metrics["cluster_sizes"] = dict(zip(unique.astype(int), counts.astype(int)))
    
    return metrics


def run_elbow_analysis(
    X_scaled: np.ndarray,
    k_range: range = range(2, 11),
    random_state: int = 42,
) -> Tuple[List[int], List[float], List[float]]:
    """Run elbow analysis to find optimal number of clusters.
    
    Args:
        X_scaled: Scaled feature array
        k_range: Range of k values to test
        random_state: Random seed
    
    Returns:
        Tuple of (k values, inertias, silhouette scores)
    """
    k_values = list(k_range)
    inertias = []
    silhouettes = []
    
    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        inertias.append(kmeans.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))
    
    return k_values, inertias, silhouettes


def calculate_cluster_profiles(
    customer_data: pd.DataFrame,
    labels: np.ndarray,
    features: List[str],
    churned_col: str = "churned",
) -> pd.DataFrame:
    """Calculate feature profiles for each cluster.
    
    Args:
        customer_data: Customer DataFrame
        labels: Cluster labels
        features: List of feature columns
        churned_col: Column name for churn indicator
    
    Returns:
        DataFrame with cluster profiles (mean values per cluster)
    """
    customer_data = customer_data.copy()
    customer_data["cluster"] = labels
    
    # Calculate mean features per cluster
    valid_features = [f for f in features if f in customer_data.columns]
    profiles = customer_data.groupby("cluster")[valid_features].mean()
    
    # Add cluster size
    profiles["cluster_size"] = customer_data.groupby("cluster").size()
    
    # Add churn rate
    if churned_col in customer_data.columns:
        customer_data["is_churned"] = (customer_data[churned_col] == "Yes").astype(int)
        profiles["churn_rate"] = customer_data.groupby("cluster")["is_churned"].mean()
    
    # Round for display
    profiles = profiles.round(2)
    
    return profiles


def calculate_churn_by_cluster(
    customer_data: pd.DataFrame,
    labels: np.ndarray,
    churned_col: str = "churned",
) -> pd.DataFrame:
    """Calculate churn statistics by cluster.
    
    Args:
        customer_data: Customer DataFrame
        labels: Cluster labels
        churned_col: Column name for churn indicator
    
    Returns:
        DataFrame with churn statistics per cluster
    """
    customer_data = customer_data.copy()
    customer_data["cluster"] = labels
    customer_data["is_churned"] = (customer_data[churned_col] == "Yes").astype(int)
    
    churn_stats = customer_data.groupby("cluster").agg({
        "is_churned": ["sum", "mean", "count"]
    }).reset_index()
    
    churn_stats.columns = ["cluster", "churned_count", "churn_rate", "total_customers"]
    churn_stats["retained_count"] = churn_stats["total_customers"] - churn_stats["churned_count"]
    churn_stats["churn_rate_pct"] = (churn_stats["churn_rate"] * 100).round(1)
    
    # Chi-square test for churn rate differences
    contingency = pd.crosstab(customer_data["cluster"], customer_data["is_churned"])
    chi2, p_value, dof, expected = stats.chi2_contingency(contingency)
    
    return churn_stats, {"chi2": chi2, "p_value": p_value, "dof": dof}


def create_elbow_plot(
    k_values: List[int],
    inertias: List[float],
    silhouettes: List[float],
    title: str = "Cluster Selection: Elbow Analysis",
) -> go.Figure:
    """Create elbow plot with inertia and silhouette scores.
    
    Args:
        k_values: List of k values tested
        inertias: List of inertia values
        silhouettes: List of silhouette scores
        title: Plot title
    
    Returns:
        Plotly Figure object
    """
    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=["Elbow Method (Inertia)", "Silhouette Score"],
    )
    
    # Inertia plot
    fig.add_trace(
        go.Scatter(
            x=k_values,
            y=inertias,
            mode="lines+markers",
            name="Inertia",
            line=dict(color=CLUSTER_COLORS[0], width=2),
            marker=dict(size=10),
        ),
        row=1, col=1,
    )
    
    # Silhouette plot
    fig.add_trace(
        go.Scatter(
            x=k_values,
            y=silhouettes,
            mode="lines+markers",
            name="Silhouette",
            line=dict(color=CLUSTER_COLORS[1], width=2),
            marker=dict(size=10),
        ),
        row=1, col=2,
    )
    
    # Mark optimal silhouette
    optimal_k = k_values[np.argmax(silhouettes)]
    optimal_sil = max(silhouettes)
    fig.add_trace(
        go.Scatter(
            x=[optimal_k],
            y=[optimal_sil],
            mode="markers",
            name=f"Optimal (k={optimal_k})",
            marker=dict(size=15, color="red", symbol="star"),
        ),
        row=1, col=2,
    )
    
    fig.update_xaxes(title_text="Number of Clusters (k)", row=1, col=1)
    fig.update_xaxes(title_text="Number of Clusters (k)", row=1, col=2)
    fig.update_yaxes(title_text="Inertia (Within-cluster SSE)", row=1, col=1)
    fig.update_yaxes(title_text="Silhouette Score", row=1, col=2)
    
    fig.update_layout(
        title=title,
        height=350,
        showlegend=False,
    )
    
    return fig


def create_cluster_scatter_plot(
    X_scaled: np.ndarray,
    labels: np.ndarray,
    customer_data: pd.DataFrame,
    features: List[str],
    title: str = "Customer Segments (PCA Projection)",
) -> go.Figure:
    """Create 2D scatter plot of clusters using PCA.
    
    Args:
        X_scaled: Scaled feature array
        labels: Cluster labels
        customer_data: Customer DataFrame
        features: List of features used
        title: Plot title
    
    Returns:
        Plotly Figure object
    """
    # Reduce to 2D with PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    
    # Create DataFrame for plotting
    plot_df = pd.DataFrame({
        "PC1": X_pca[:, 0],
        "PC2": X_pca[:, 1],
        "Cluster": labels.astype(str),
        "customer_id": customer_data["customer_id"].values,
        "churned": customer_data["churned"].values,
    })
    
    fig = px.scatter(
        plot_df,
        x="PC1",
        y="PC2",
        color="Cluster",
        symbol="churned",
        title=title,
        color_discrete_sequence=CLUSTER_COLORS,
        hover_data=["customer_id", "churned"],
    )
    
    # Update marker size
    fig.update_traces(marker=dict(size=8, opacity=0.7))
    
    # Add variance explained to axis labels
    var_explained = pca.explained_variance_ratio_
    fig.update_xaxes(title=f"PC1 ({var_explained[0]:.1%} variance)")
    fig.update_yaxes(title=f"PC2 ({var_explained[1]:.1%} variance)")
    
    fig.update_layout(
        height=450,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="right",
            x=0.99,
        ),
    )
    
    return fig


def create_cluster_profile_heatmap(
    profiles: pd.DataFrame,
    title: str = "Cluster Feature Profiles (Z-scores)",
) -> go.Figure:
    """Create heatmap showing feature profiles across clusters.
    
    Args:
        profiles: DataFrame with cluster profiles
        title: Plot title
    
    Returns:
        Plotly Figure object
    """
    # Exclude non-feature columns
    exclude_cols = ["cluster_size", "churn_rate"]
    feature_cols = [c for c in profiles.columns if c not in exclude_cols]
    
    # Z-score normalize for visualization
    profile_data = profiles[feature_cols].copy()
    z_scores = (profile_data - profile_data.mean()) / profile_data.std()
    
    fig = go.Figure(data=go.Heatmap(
        z=z_scores.values,
        x=feature_cols,
        y=[f"Cluster {i}" for i in z_scores.index],
        colorscale="RdBu_r",
        zmid=0,
        text=profile_data.values.round(1),
        texttemplate="%{text}",
        textfont={"size": 10},
        colorbar=dict(title="Z-score"),
    ))
    
    fig.update_layout(
        title=title,
        xaxis_title="Feature",
        yaxis_title="Cluster",
        height=max(300, len(profiles) * 50),
        xaxis=dict(tickangle=45),
    )
    
    return fig


def create_churn_by_cluster_chart(
    churn_stats: pd.DataFrame,
    chi2_results: Dict,
    title: str = "Churn Rate by Customer Segment",
) -> go.Figure:
    """Create bar chart showing churn rates by cluster.
    
    Args:
        churn_stats: DataFrame with churn statistics
        chi2_results: Dict with chi-square test results
        title: Plot title
    
    Returns:
        Plotly Figure object
    """
    fig = go.Figure()
    
    # Add churn rate bars
    fig.add_trace(go.Bar(
        x=[f"Cluster {i}" for i in churn_stats["cluster"]],
        y=churn_stats["churn_rate_pct"],
        marker_color=[CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i in churn_stats["cluster"]],
        text=[f"{v:.1f}%" for v in churn_stats["churn_rate_pct"]],
        textposition="outside",
        name="Churn Rate",
    ))
    
    # Add overall average line
    overall_rate = (churn_stats["churned_count"].sum() / churn_stats["total_customers"].sum()) * 100
    fig.add_hline(
        y=overall_rate,
        line_dash="dash",
        line_color="black",
        annotation_text=f"Overall: {overall_rate:.1f}%",
        annotation_position="right",
    )
    
    # Add p-value to title
    p_val = chi2_results["p_value"]
    significance = "significant" if p_val < 0.05 else "not significant"
    full_title = f"{title}<br><sub>Chi-square test: χ²={chi2_results['chi2']:.2f}, p={p_val:.4f} ({significance})</sub>"
    
    fig.update_layout(
        title=full_title,
        xaxis_title="Customer Segment",
        yaxis_title="Churn Rate (%)",
        showlegend=False,
        height=400,
    )
    
    return fig


def create_cluster_comparison_radar(
    profiles: pd.DataFrame,
    features_to_show: Optional[List[str]] = None,
    title: str = "Cluster Comparison Radar Chart",
) -> go.Figure:
    """Create radar chart comparing cluster profiles.
    
    Args:
        profiles: DataFrame with cluster profiles
        features_to_show: List of features to include (None for auto-select)
        title: Plot title
    
    Returns:
        Plotly Figure object
    """
    # Select features to show
    exclude_cols = ["cluster_size", "churn_rate"]
    available_features = [c for c in profiles.columns if c not in exclude_cols]
    
    if features_to_show:
        features = [f for f in features_to_show if f in available_features]
    else:
        features = available_features[:8]  # Limit to 8 for readability
    
    # Normalize to 0-1 range for radar
    profile_data = profiles[features].copy()
    normalized = (profile_data - profile_data.min()) / (profile_data.max() - profile_data.min() + 1e-10)
    
    fig = go.Figure()
    
    for i, cluster in enumerate(normalized.index):
        values = normalized.loc[cluster].tolist()
        values.append(values[0])  # Close the polygon
        
        fig.add_trace(go.Scatterpolar(
            r=values,
            theta=features + [features[0]],
            fill='toself',
            name=f"Cluster {cluster}",
            line=dict(color=CLUSTER_COLORS[i % len(CLUSTER_COLORS)]),
            fillcolor=CLUSTER_COLORS[i % len(CLUSTER_COLORS)].replace(")", ", 0.3)").replace("rgb", "rgba").replace("#", "rgba(") if "#" in CLUSTER_COLORS[i % len(CLUSTER_COLORS)] else CLUSTER_COLORS[i % len(CLUSTER_COLORS)],
            opacity=0.7,
        ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1]),
        ),
        title=title,
        height=450,
        showlegend=True,
    )
    
    return fig


def get_cluster_descriptions(
    profiles: pd.DataFrame,
    churn_stats: pd.DataFrame,
    features: List[str],
) -> Dict[int, str]:
    """Generate text descriptions for each cluster.
    
    Args:
        profiles: DataFrame with cluster profiles
        churn_stats: DataFrame with churn statistics
        features: List of feature names
    
    Returns:
        Dictionary mapping cluster ID to description string
    """
    descriptions = {}
    
    # Calculate z-scores for feature comparison
    exclude_cols = ["cluster_size", "churn_rate"]
    feature_cols = [c for c in profiles.columns if c not in exclude_cols]
    z_scores = (profiles[feature_cols] - profiles[feature_cols].mean()) / profiles[feature_cols].std()
    
    for cluster in profiles.index:
        desc_parts = []
        
        # Get cluster size and churn rate
        size = profiles.loc[cluster, "cluster_size"]
        churn_rate = churn_stats[churn_stats["cluster"] == cluster]["churn_rate_pct"].values[0]
        desc_parts.append(f"**{int(size)} customers** ({churn_rate:.1f}% churn rate)")
        
        # Find distinctive features (|z| > 0.5)
        cluster_z = z_scores.loc[cluster]
        high_features = cluster_z[cluster_z > 0.5].sort_values(ascending=False)
        low_features = cluster_z[cluster_z < -0.5].sort_values()
        
        if len(high_features) > 0:
            high_names = ", ".join(high_features.head(3).index.tolist())
            desc_parts.append(f"High: {high_names}")
        
        if len(low_features) > 0:
            low_names = ", ".join(low_features.head(3).index.tolist())
            desc_parts.append(f"Low: {low_names}")
        
        descriptions[cluster] = " | ".join(desc_parts)
    
    return descriptions
