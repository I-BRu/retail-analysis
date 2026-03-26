"""Retail Analysis Streamlit App."""
import streamlit as st
import pandas as pd
import numpy as np
from retail_analysis.stats import (
    load_data,
    get_unique_customers,
    compute_aggregate_stats,
    get_customer_details,
)
from retail_analysis.data_viz import (
    create_customer_map,
    create_categorical_boxplot,
    create_stacked_bar_chart,
)
from retail_analysis.churn_model import (
    get_available_features,
    prepare_data,
    train_model,
    evaluate_model,
    create_confusion_matrix_plot,
    create_feature_importance_plot,
    create_roc_curve_plot,
    create_pr_curve_plot,
    save_model,
    load_model,
)
from retail_analysis.survival_analysis import (
    create_survival_curve,
    create_survival_curve_by_category,
    prepare_cox_data,
    fit_cox_model,
    get_cox_summary,
    create_hazard_ratio_plot,
    create_coefficient_plot,
    get_significant_features,
    DEFAULT_COX_FEATURES,
)
from retail_analysis.timeline_clustering import (
    run_timeline_clustering, 
    run_elbow_analysis,
    compute_all_feature_importance,
    compute_feature_importance_anova,
    compute_feature_importance_variance_ratio,
    compute_feature_importance_mutual_info,
    compute_feature_importance_random_forest,
    create_feature_importance_plot as create_timeline_feature_importance_plot,
)
from retail_analysis.feature_clustering import (
    prepare_clustering_data,
    run_clustering,
    evaluate_clustering,
    run_elbow_analysis as run_feature_elbow_analysis,
    calculate_cluster_profiles,
    calculate_churn_by_cluster,
    create_elbow_plot,
    create_cluster_scatter_plot,
    create_cluster_profile_heatmap,
    create_churn_by_cluster_chart,
    create_cluster_comparison_radar,
    get_cluster_descriptions,
    DEFAULT_CLUSTERING_FEATURES,
)

st.set_page_config(
    page_title="Retail Analysis",
    page_icon="🛒",
    layout="wide",
)


@st.cache_data
def load_cached_data():
    """Load and cache the retail data."""
    return load_data()


@st.cache_data
def get_cached_stats(df):
    """Compute and cache aggregate statistics."""
    return compute_aggregate_stats(df)


@st.cache_data
def get_cached_customers(df):
    """Get and cache unique customers."""
    return get_unique_customers(df)


# Load data
df = load_cached_data()
stats = get_cached_stats(df)
customers_df = get_cached_customers(df)

# --- Sidebar ---
st.sidebar.title("🛒 Retail Analysis")
st.sidebar.markdown("---")

# Aggregate Stats Section
st.sidebar.header("📊 Dataset Overview")
st.sidebar.metric("Total Customers", f"{stats['unique_customers']:,}")
st.sidebar.metric("Total Transactions", f"{stats['total_transactions']:,}")
st.sidebar.metric("Avg Transactions/Customer", stats['avg_transactions_per_customer'])

st.sidebar.markdown("---")

# Churn & Loyalty
st.sidebar.subheader("Churn & Loyalty")
col1, col2 = st.sidebar.columns(2)
col1.metric("Churn Rate", f"{stats['churn_rate']}%")
col2.metric("Loyalty Rate", f"{stats['loyalty_rate']}%")

st.sidebar.markdown("---")

# Age Distribution
st.sidebar.subheader("Age Distribution")
for age_range, count in stats['age_distribution'].items():
    pct = count / stats['unique_customers'] * 100
    st.sidebar.text(f"{age_range}: {count:,} ({pct:.1f}%)")

st.sidebar.markdown("---")

# Gender Distribution
st.sidebar.subheader("Gender Distribution")
for gender, count in stats['gender_distribution'].items():
    pct = count / stats['unique_customers'] * 100
    st.sidebar.text(f"{gender}: {count:,} ({pct:.1f}%)")

st.sidebar.markdown("---")

# Income Distribution
st.sidebar.subheader("Income Distribution")
for income, count in stats['income_distribution'].items():
    pct = count / stats['unique_customers'] * 100
    st.sidebar.text(f"{income}: {count:,} ({pct:.1f}%)")

st.sidebar.markdown("---")

# Customer Time Spans (in months)
st.sidebar.subheader("Stats for Months Active")

# Calculate time span per customer (first to last transaction)
@st.cache_data
def get_customer_time_spans(df):
    """Calculate time span in months for each customer."""
    df_dates = df.copy()
    df_dates['transaction_date'] = pd.to_datetime(df_dates['transaction_date'])
    
    customer_spans = df_dates.groupby('customer_id').agg(
        first_txn=('transaction_date', 'min'),
        last_txn=('transaction_date', 'max')
    )
    # Calculate span in months
    customer_spans['span_days'] = (customer_spans['last_txn'] - customer_spans['first_txn']).dt.days
    customer_spans['span_months'] = customer_spans['span_days'] / 30.44  # Average days per month
    return customer_spans['span_months']

time_spans = get_customer_time_spans(df)

# Display percentile statistics
st.sidebar.text(f"Max:    {time_spans.max():.1f} months")
st.sidebar.text(f"75%:    {time_spans.quantile(0.75):.1f} months")
st.sidebar.text(f"Median: {time_spans.median():.1f} months")
st.sidebar.text(f"25%:    {time_spans.quantile(0.25):.1f} months")
st.sidebar.text(f"Min:    {time_spans.min():.1f} months")

st.sidebar.markdown("---")

# Customer Selection
st.sidebar.header("👤 Select Customer")
customer_ids = sorted(customers_df["customer_id"].unique())
selected_customer = st.sidebar.selectbox(
    "Customer ID",
    options=customer_ids,
    index=0,
    help="Select a customer to view their details"
)

# Display selected customer details
if selected_customer:
    customer_info = get_customer_details(df, selected_customer)
    if customer_info:
        st.sidebar.markdown("---")
        st.sidebar.subheader("Customer Details")
        st.sidebar.text(f"Age: {customer_info['age']}")
        st.sidebar.text(f"Gender: {customer_info['gender']}")
        st.sidebar.text(f"Income: {customer_info['income_bracket']}")
        st.sidebar.text(f"Loyalty: {customer_info['loyalty_program']}")
        st.sidebar.text(f"Churned: {customer_info['churned']}")
        st.sidebar.text(f"City: {customer_info['customer_city']}")
        st.sidebar.text(f"Transactions: {customer_info['total_transactions']}")
        if customer_info.get('avg_purchase_value'):
            st.sidebar.text(f"Avg Purchase: ${customer_info['avg_purchase_value']:.2f}")

st.sidebar.markdown("---")
st.sidebar.header("Resources")
st.sidebar.markdown("GitHub: [Retail Analysis Streamlit Web App](https://github.com/michhar/retail-analysis-streamlit-app)")



# --- Main Content ---
st.title("🛒 Retail Data Analysis")
st.markdown("Explore customer behavior, churn, and temporal trends within a synthetic retail time series dataset.")

# Custom CSS for pastel colored tabs
st.markdown("""
<style>
    /* Tab styling with pastel colors */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        border-radius: 8px 8px 0 0;
    }
    .stTabs [data-baseweb="tab-list"] button:nth-child(1) {
        background-color: #FFD6E0;  /* Pastel pink */
    }
    .stTabs [data-baseweb="tab-list"] button:nth-child(5) {
        background-color: #B4E7FF;  /* Pastel blue */
    }
    .stTabs [data-baseweb="tab-list"] button:nth-child(4) {
        background-color: #C1FFC1;  /* Pastel green */
    }        
    .stTabs [data-baseweb="tab-list"] button:nth-child(3) {
        background-color: #FFFACD;  /* Pastel yellow */
    }
    .stTabs [data-baseweb="tab-list"] button:nth-child(2) {
        background-color: #FFE5B4;  /* Pastel peach */
    }
    .stTabs [data-baseweb="tab-list"] button:nth-child(6) {
        background-color: #E0D6FF;  /* Pastel lavender */
    }
    .stTabs [data-baseweb="tab-list"] button:nth-child(7) {
        background-color: #FFD6F6;  /* Pastel magenta */
    }
    .stTabs [data-baseweb="tab-list"] button:nth-child(8) {
        background-color: #D6F6FF;  /* Pastel cyan */
    }
    .stTabs [data-baseweb="tab"] p {
        color: #333333;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

# Create 8 tabs for each analysis theme
tab1, tab2, tab3 = st.tabs([
    "Customer Behavior",
    "Churn & Retention",
    "Temporal Trends",
])

with tab1:
    st.header("Customer Behavior & Segmentation")
    
    # Customer location map
    st.subheader("Customer Locations")
    st.markdown(
        """
        The map below shows customer locations (using zip code lat/lon) across the US.
        - **Point color** indicates income bracket
        - **Star Shape** indicates churned customers (Circle for non-churned)
        """
    )
    
    # Create and display the map
    customer_map = create_customer_map(df)
    st.plotly_chart(customer_map, use_container_width=True)
    
    st.markdown("---")
    
    # Age bracket vs purchase value boxplot
    st.subheader("Purchase Value by Age Bracket")
    st.markdown(
        """
        The boxplot below shows the distribution of average purchase values across different
        age brackets. The box represents the interquartile range (IQR), with the median shown
        as the line inside the box. Whiskers extend to 1.5x IQR, and outliers are shown as points.
        """
    )
    # Create age brackets in the dataframe
    df_with_age_bracket = df.copy()
    age_bins = [0, 25, 35, 45, 55, 65, 100]
    age_labels = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    df_with_age_bracket["age_bracket"] = pd.cut(
        df_with_age_bracket["age"], 
        bins=age_bins, 
        labels=age_labels
    )
    
    age_boxplot = create_categorical_boxplot(
        df=df_with_age_bracket,
        x_col="age_bracket",
        y_col="avg_purchase_value",
        title="Average Purchase Value by Age Bracket",
        x_label="Age Bracket",
        y_label="Average Purchase Value ($)",
        category_order=age_labels,
    )
    st.plotly_chart(age_boxplot, use_container_width=True)
    
    st.markdown("---")
    
    # Purchase frequency vs age boxplot
    st.subheader("Customer Age by Purchase Frequency")
    st.markdown(
        """
        The boxplot below shows the age distribution of customers across different
        purchase frequency categories. This helps identify if purchase frequency patterns (e.g., weekly, monthly) vary by age.
        """
    )
    frequency_order = ["Daily", "Weekly", "Monthly", "Yearly"]
    freq_boxplot = create_categorical_boxplot(
        df=df,
        x_col="purchase_frequency",
        y_col="age",
        title="Customer Age by Purchase Frequency",
        x_label="Purchase Frequency",
        y_label="Age",
        category_order=frequency_order,
    )
    st.plotly_chart(freq_boxplot, use_container_width=True)
    
    st.markdown("---")
    
    # Online vs In-Store purchases by state
    st.subheader("Online vs In-Store Purchases by State")
    st.markdown(
        """
        The stacked bar chart below shows the total number of online and in-store purchases
        by customer state. This helps identify regional shopping preferences and channel mix.
        """
    )
    state_purchase_chart = create_stacked_bar_chart(
        df=df,
        x_col="customer_state",
        y_cols=["online_purchases", "in_store_purchases"],
        title="Online vs In-Store Purchases by State",
        x_label="State",
        y_label="Total Purchases",
        legend_labels=["Online", "In-Store"],
    )
    st.plotly_chart(state_purchase_chart, use_container_width=True)
    
    st.markdown("---")
    
    # Online vs In-Store purchases by age bracket
    st.subheader("Online vs In-Store Purchases by Age Bracket")
    st.markdown(
        """
        The stacked bar chart below shows the total number of online and in-store purchases
        by age bracket. This helps identify how shopping channel preferences vary by age.
        """
    )
    # Create age brackets for the chart
    df_age_bracket = df.copy()
    age_bins = [0, 25, 35, 45, 55, 65, 100]
    age_labels = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    df_age_bracket["age_bracket"] = pd.cut(
        df_age_bracket["age"], 
        bins=age_bins, 
        labels=age_labels
    )
    age_purchase_chart = create_stacked_bar_chart(
        df=df_age_bracket,
        x_col="age_bracket",
        y_cols=["online_purchases", "in_store_purchases"],
        title="Online vs In-Store Purchases by Age Bracket",
        x_label="Age Bracket",
        y_label="Total Purchases",
        legend_labels=["Online", "In-Store"],
        category_order=age_labels,
    )
    st.plotly_chart(age_purchase_chart, use_container_width=True)
    
    st.markdown("---")
    
    # --- Customer Segmentation via Feature Clustering ---
    st.subheader("Customer Segmentation (Behavioral Clustering)")
    st.markdown(
        """
        **Behavioral clustering** groups customers based on their purchase patterns, 
        engagement levels, and shopping behavior—not predefined archetypes. This data-driven 
        approach reveals natural customer segments that may have different churn risks.
        
        **Why this matters:** Unlike archetypes (which are assigned), these segments emerge 
        from actual customer behavior, potentially revealing hidden patterns that impact 
        retention and marketing strategies.
        """
    )
    
    # Feature selection for clustering
    with st.expander("⚙️ Clustering Settings", expanded=False):
        st.markdown("**Select features for customer segmentation:**")
        
        # Group features by type
        available_cluster_features = [col for col in df.columns if col not in [
            "customer_id", "transaction_id", "transaction_date", "churned", "archetype",
            "product_id", "product_name", "promotion_id", "last_purchase_date",
        ]]
        
        behavior_feats = [f for f in available_cluster_features if f in [
            "avg_purchase_value", "purchase_frequency", "total_transactions",
            "total_sales", "avg_items_per_transaction", "avg_transaction_value",
        ]]
        engagement_feats = [f for f in available_cluster_features if f in [
            "customer_support_calls", "website_visits", "app_usage",
            "online_purchases", "in_store_purchases",
        ]]
        discount_feats = [f for f in available_cluster_features if f in [
            "avg_discount_used", "total_discounts_received",
        ]]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Purchase Behavior**")
            selected_behavior_cluster = st.multiselect(
                "Behavior",
                options=behavior_feats,
                default=[f for f in ["avg_purchase_value", "total_transactions", "total_sales"] if f in behavior_feats],
                key="cluster_behavior",
                label_visibility="collapsed"
            )
        with col2:
            st.markdown("**Engagement**")
            selected_engagement_cluster = st.multiselect(
                "Engagement",
                options=engagement_feats,
                default=[f for f in ["customer_support_calls", "online_purchases", "in_store_purchases"] if f in engagement_feats],
                key="cluster_engagement",
                label_visibility="collapsed"
            )
        with col3:
            st.markdown("**Discounts**")
            selected_discount_cluster = st.multiselect(
                "Discounts",
                options=discount_feats,
                default=[f for f in ["avg_discount_used"] if f in discount_feats],
                key="cluster_discounts",
                label_visibility="collapsed"
            )
        
        st.markdown("---")
        
        col_k, col_auto = st.columns([1, 2])
        with col_k:
            n_clusters = st.slider("Number of Clusters", 2, 8, 4, key="n_clusters")
        with col_auto:
            show_elbow = st.checkbox("Show elbow analysis to help choose k", value=False)
    
    cluster_features = selected_behavior_cluster + selected_engagement_cluster + selected_discount_cluster
    
    if len(cluster_features) >= 2:
        # Prepare and run clustering
        with st.spinner("Running customer segmentation..."):
            customer_data, X_scaled, scaler = prepare_clustering_data(df, cluster_features)
            kmeans, labels = run_clustering(X_scaled, n_clusters=n_clusters)
            metrics = evaluate_clustering(X_scaled, labels, customer_data)
            profiles = calculate_cluster_profiles(customer_data, labels, cluster_features)
            churn_stats, chi2_results = calculate_churn_by_cluster(customer_data, labels)
        
        # Show elbow analysis if requested
        if show_elbow:
            with st.spinner("Running elbow analysis..."):
                k_values, inertias, silhouettes = run_feature_elbow_analysis(X_scaled)
            elbow_fig = create_elbow_plot(k_values, inertias, silhouettes)
            st.plotly_chart(elbow_fig, use_container_width=True)
            
            optimal_k = k_values[np.argmax(silhouettes)]
            st.info(f"📊 Based on silhouette score, the optimal number of clusters is **{optimal_k}**. "
                   f"The elbow in inertia also suggests a good cutoff around k=3-5.")
        
        # Clustering metrics
        st.markdown("#### 📏 Clustering Quality Metrics")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Silhouette Score", f"{metrics['silhouette_score']:.3f}",
                   help="Measures cluster cohesion. Range: -1 to 1, higher is better. >0.5 is strong.")
        col2.metric("Calinski-Harabasz", f"{metrics['calinski_harabasz_score']:.0f}",
                   help="Ratio of between to within cluster variance. Higher is better.")
        col3.metric("Davies-Bouldin", f"{metrics['davies_bouldin_score']:.3f}",
                   help="Measures cluster separation. Lower is better. <1 is good.")
        if "nmi_with_archetype" in metrics:
            col4.metric("NMI vs Archetype", f"{metrics['nmi_with_archetype']:.3f}",
                       help="Alignment with predefined archetypes. 0=random, 1=perfect match.")
        
        st.markdown(
            """
            <div style="background-color: #f0f2f6; padding: 10px; border-radius: 5px; margin: 10px 0;">
            <b>📊 Metric Interpretation:</b><br>
            • <b>Silhouette > 0.5</b>: Strong cluster structure<br>
            • <b>Davies-Bouldin < 1</b>: Good cluster separation<br>
            • <b>Low NMI vs Archetype</b>: Behavioral segments differ from predefined archetypes (may reveal new insights!)
            </div>
            """,
            unsafe_allow_html=True
        )
        
        st.markdown("---")
        
        # Cluster visualization - PCA scatter plot
        st.markdown("#### Customer Segment Visualization")
        st.markdown(
            """
            The scatter plot below shows customers projected into 2D using PCA. 
            Each color represents a different behavioral segment, and shapes indicate 
            churn status. Well-separated clusters indicate distinct customer types.
            
            *Why PCA?* With many features, we can't visualize directly. PCA preserves 
            the most important variance in 2 dimensions for visualization.
            """
        )
        scatter_fig = create_cluster_scatter_plot(X_scaled, labels, customer_data, cluster_features)
        st.plotly_chart(scatter_fig, use_container_width=True)
        
        st.markdown("---")
        
        # Churn by cluster - KEY INSIGHT
        st.markdown("#### Churn Risk by Segment")
        st.markdown(
            """
            This chart shows how churn rates differ across customer segments. 
            Segments with above-average churn are high-priority targets for retention efforts.
            """
        )
        churn_fig = create_churn_by_cluster_chart(churn_stats, chi2_results)
        st.plotly_chart(churn_fig, use_container_width=True)
        
        # Add interpretation
        high_churn_clusters = churn_stats[churn_stats["churn_rate_pct"] > churn_stats["churn_rate_pct"].mean()]
        low_churn_clusters = churn_stats[churn_stats["churn_rate_pct"] <= churn_stats["churn_rate_pct"].mean()]
        
        if len(high_churn_clusters) > 0:
            high_risk_ids = high_churn_clusters["cluster"].tolist()
            st.warning(f"⚠️ **High-risk segments:** Clusters {high_risk_ids} have above-average churn rates. "
                      f"Review their profiles below to understand what drives churn in these groups.")
        
        st.markdown("---")
        
        # Cluster profiles - detailed view
        st.markdown("#### Segment Profiles")
        st.markdown(
            """
            The heatmap shows how each segment compares on different features. 
            Red indicates above-average values, blue indicates below-average.
            """
        )
        
        profile_heatmap = create_cluster_profile_heatmap(profiles)
        st.plotly_chart(profile_heatmap, use_container_width=True)
        
        # Segment descriptions
        descriptions = get_cluster_descriptions(profiles, churn_stats, cluster_features)
        
        st.markdown("**Segment Summaries:**")
        for cluster, desc in descriptions.items():
            cluster_churn = churn_stats[churn_stats["cluster"] == cluster]["churn_rate_pct"].values[0]
            avg_churn = churn_stats["churn_rate_pct"].mean()
            risk_emoji = "🔴" if cluster_churn > avg_churn else "🟢"
            st.markdown(f"- {risk_emoji} **Cluster {cluster}:** {desc}")
        
        # Raw data table in expander
        with st.expander("📊 Detailed Cluster Statistics"):
            st.markdown("**Cluster Profiles (Raw Values):**")
            st.dataframe(profiles.round(2), use_container_width=True)
            
            st.markdown("**Churn Statistics by Cluster:**")
            display_churn = churn_stats[["cluster", "total_customers", "churned_count", "retained_count", "churn_rate_pct"]]
            display_churn.columns = ["Cluster", "Total Customers", "Churned", "Retained", "Churn Rate (%)"]
            st.dataframe(display_churn, use_container_width=True, hide_index=True)
    else:
        st.info("Select at least 2 features to run customer segmentation.")

with tab2:
    st.header("Churn & Retention Analysis")
    st.markdown(
        """
        This section identifies factors that predict customer churn, including recency of
        purchases, support interactions, and discount usage. It helps pinpoint at-risk
        customers before they leave.
        """
    )
    
    # Kaplan-Meier Survival Curve
    st.subheader("Customer Churn Analysis")
    st.markdown(
        """
        The Kaplan-Meier curve shows the probability of customer retention over time.
        Customers who have not churned are considered "surviving" in the analysis.
        """
    )
    survival_fig, survival_metrics = create_survival_curve(df)
    st.plotly_chart(survival_fig, use_container_width=True)
    
    # Display overall survival metrics
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    with col_m1:
        st.metric("Concordance Index", f"{survival_metrics['concordance_index']:.3f}" if survival_metrics.get('concordance_index') else "N/A")
    with col_m2:
        median_surv = survival_metrics.get('median_survival_time')
        st.metric('Median "Survival"', f"{median_surv:.1f} years" if median_surv else "Not reached")
    with col_m3:
        st.metric("Total Customers", survival_metrics.get('n_customers', 0))
    with col_m4:
        st.metric("Churned", f"{survival_metrics.get('n_events', 0)} ({100*survival_metrics.get('n_events', 0)/max(1, survival_metrics.get('n_customers', 1)):.1f}%)")
    
    st.markdown("---")
    
    # Survival curves by product category
    survival_by_category_fig, category_metrics = create_survival_curve_by_category(df)
    st.plotly_chart(survival_by_category_fig, use_container_width=True)
    
    # Display log-rank test results
    if category_metrics.get('logrank_test') and 'p_value' in category_metrics['logrank_test']:
        logrank = category_metrics['logrank_test']
        p_val = logrank['p_value']
        significance = "✅ Significant" if p_val < 0.05 else "❌ Not significant"
        
        st.markdown(f"""
        **Log-Rank Test Results** (comparing all categories):
        - Test Statistic: {logrank['test_statistic']:.2f}
        - p-value: {p_val:.4f} ({significance} at α=0.05)
        - Degrees of Freedom: {logrank['degrees_of_freedom']}
        """)
        
        # Show pairwise comparisons in an expander
        if category_metrics.get('pairwise_logrank'):
            with st.expander("Pairwise Log-Rank Comparisons"):
                pairwise_data = []
                for comparison, p in category_metrics['pairwise_logrank'].items():
                    sig = "✅" if p < 0.05 else ""
                    pairwise_data.append({
                        'Comparison': comparison,
                        'p-value': f"{p:.4f}",
                        'Significant (α=0.05)': sig
                    })
                st.dataframe(pd.DataFrame(pairwise_data), hide_index=True)
    
    # Show concordance indices by category
    if category_metrics.get('category_metrics'):
        with st.expander("Category-Level Metrics"):
            cat_data = []
            for cat, metrics in category_metrics['category_metrics'].items():
                cat_data.append({
                    'Category': cat,
                    'Customers': metrics['n_customers'],
                    'Churned': metrics['n_events'],
                    'Churn Rate': f"{100*metrics['n_events']/max(1, metrics['n_customers']):.1f}%",
                    'C-Index': f"{metrics['concordance_index']:.3f}" if metrics.get('concordance_index') else "N/A"
                })
            st.dataframe(pd.DataFrame(cat_data), hide_index=True)
    
    st.markdown("---")
    
    # --- Cox Proportional Hazards Regression ---
    st.subheader("⚠️ Hazard Modeling (Cox Regression)")
    st.markdown(
        """
        **Cox Proportional Hazards regression** identifies which customer characteristics 
        accelerate or delay churn. Unlike Kaplan-Meier (which only shows survival curves), 
        Cox regression quantifies the effect of each feature on churn risk through 
        **hazard ratios**.
        
        **How to interpret hazard ratios:**
        - **HR > 1**: Feature *increases* churn risk (e.g., HR=1.5 means 50% higher risk)
        - **HR < 1**: Feature *decreases* churn risk (e.g., HR=0.7 means 30% lower risk)
        - **HR = 1**: Feature has no effect on churn risk
        """
    )
    
    # Feature selection for Cox model
    with st.expander("Select Features for Cox Model", expanded=False):
        st.markdown(
            """
            Choose which customer characteristics to analyze. The model will determine 
            which features significantly impact churn timing.
            """
        )
        
        # Get available numeric and categorical features
        cox_available = [col for col in df.columns if col not in [
            "customer_id", "transaction_id", "transaction_date", "churned",
            "product_id", "product_name", "promotion_id", "last_purchase_date",
            "first_purchase_date", "cohort", "transaction_period", "periods_since_first"
        ]]
        
        # Group by type
        demo_cox = [f for f in cox_available if f in [
            "age", "gender", "income_bracket", "number_of_children",
            "education_level", "marital_status", "loyalty_program"
        ]]
        behavior_cox = [f for f in cox_available if f in [
            "avg_purchase_value", "purchase_frequency", "total_transactions",
            "total_sales", "avg_discount_used", "total_discounts_received",
            "online_purchases", "in_store_purchases", "avg_items_per_transaction"
        ]]
        engagement_cox = [f for f in cox_available if f in [
            "customer_support_calls", "website_visits", "app_usage",
            "email_subscriptions", "social_media_engagement"
        ]]
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Demographics**")
            selected_demo_cox = st.multiselect(
                "Demo features",
                options=demo_cox,
                default=[f for f in ["age", "loyalty_program"] if f in demo_cox],
                key="cox_demo",
                label_visibility="collapsed"
            )
        with col2:
            st.markdown("**Purchase Behavior**")
            selected_behavior_cox = st.multiselect(
                "Behavior features",
                options=behavior_cox,
                default=[f for f in ["avg_purchase_value", "purchase_frequency", "total_transactions", "avg_discount_used"] if f in behavior_cox],
                key="cox_behavior",
                label_visibility="collapsed"
            )
        with col3:
            st.markdown("**Engagement**")
            selected_engagement_cox = st.multiselect(
                "Engagement features",
                options=engagement_cox,
                default=[f for f in ["customer_support_calls"] if f in engagement_cox],
                key="cox_engagement",
                label_visibility="collapsed"
            )
    
    cox_features = selected_demo_cox + selected_behavior_cox + selected_engagement_cox
    
    if len(cox_features) >= 1:
        # Prepare and fit Cox model
        with st.spinner("Fitting Cox Proportional Hazards model..."):
            cox_data, used_features = prepare_cox_data(df, cox_features)
            cph, cox_metrics = fit_cox_model(cox_data)
        
        if cox_metrics.get("converged", False):
            # Display model metrics
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Concordance Index", f"{cox_metrics['concordance_index']:.3f}")
            col2.metric("Observations", cox_metrics['n_observations'])
            col3.metric("Events (Churned)", cox_metrics['n_events'])
            col4.metric("Features Analyzed", len(used_features))
            
            st.markdown(
                """
                <div style="background-color: #f0f2f6; padding: 10px; border-radius: 5px; margin: 10px 0;">
                <b>📊 Concordance Index Interpretation:</b> The C-index measures how well the model 
                ranks customers by churn risk. Values range from 0.5 (random) to 1.0 (perfect). 
                A C-index > 0.7 indicates good discrimination ability.
                </div>
                """,
                unsafe_allow_html=True
            )
            
            # Get significant features
            sig_features = get_significant_features(cph)
            
            # Display key findings
            col_inc, col_dec = st.columns(2)
            
            with col_inc:
                st.markdown("#### 🔴 Features That INCREASE Churn Risk")
                if sig_features["risk_increasers"]:
                    for feat in sig_features["risk_increasers"][:5]:
                        hr = feat["hazard_ratio"]
                        pct_increase = (hr - 1) * 100
                        st.markdown(
                            f"- **{feat['feature']}**: HR = {hr:.2f} "
                            f"(+{pct_increase:.0f}% risk per unit increase)"
                        )
                else:
                    st.info("No significant risk-increasing features found.")
            
            with col_dec:
                st.markdown("#### 🟢 Features That DECREASE Churn Risk")
                if sig_features["risk_decreasers"]:
                    for feat in sig_features["risk_decreasers"][:5]:
                        hr = feat["hazard_ratio"]
                        pct_decrease = (1 - hr) * 100
                        st.markdown(
                            f"- **{feat['feature']}**: HR = {hr:.2f} "
                            f"(-{pct_decrease:.0f}% risk per unit increase)"
                        )
                else:
                    st.info("No significant risk-decreasing features found.")
            
            st.markdown("---")
            
            # Visualizations - show only the hazard ratio plot (most actionable)
            st.markdown("#### Hazard Ratio Forest Plot")
            st.markdown(
                """
                The forest plot below shows hazard ratios with 95% confidence intervals. 
                Features are colored by their effect:
                - **Red** = Increases churn risk (HR > 1)
                - **Green** = Decreases churn risk (HR < 1)
                - **Darker colors** = Statistically significant (p < 0.05)
                
                *Why just one visualization?* The hazard ratio plot provides the most 
                actionable insights - it shows both the direction and magnitude of each 
                feature's effect on churn, with confidence intervals to assess reliability.
                """
            )
            
            hr_plot = create_hazard_ratio_plot(cph, top_n=12)
            st.plotly_chart(hr_plot, use_container_width=True)
            
            # Detailed coefficient table in expander
            with st.expander("📋 Full Cox Model Results"):
                st.markdown(
                    """
                    **Coefficient Interpretation:**
                    - `coef`: Log hazard ratio (positive = higher risk, negative = lower risk)
                    - `exp(coef)`: Hazard ratio
                    - `se(coef)`: Standard error of the coefficient
                    - `p`: p-value (< 0.05 indicates statistical significance)
                    - `95% CI`: Confidence interval for the hazard ratio
                    """
                )
                cox_summary = get_cox_summary(cph)
                display_cols = ["coef", "exp(coef)", "se(coef)", "p", 
                               "exp(coef) lower 95%", "exp(coef) upper 95%", 
                               "effect", "significant"]
                display_cols = [c for c in display_cols if c in cox_summary.columns]
                st.dataframe(cox_summary[display_cols], use_container_width=True)
        else:
            st.error(f"Cox model failed to converge: {cox_metrics.get('error', 'Unknown error')}")
    else:
        st.info("Select at least one feature to run Cox regression analysis.")
    
    st.markdown("---")
    
    # Model Training Section
    st.subheader("Churn Prediction Model")
    st.markdown(
        """
        Train a Random Forest classifier to predict customer churn. Select features,
        train the model, and evaluate its performance.
        """
    )
    
    # Get available features
    available_features = get_available_features(df)
    
    # Feature selection
    with st.expander("Select Features for Model", expanded=True):
        st.markdown("Choose which features to include in the churn prediction model:")
        
        # Group features by category for better UX
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("**Demographics & Loyalty**")
            demo_features = [f for f in available_features if f in [
                "age", "gender", "income_bracket", "number_of_children",
                "education_level", "marital_status", "customer_state",
                "loyalty_program", "membership_years"
            ]]
            demo_defaults = [f for f in demo_features if f in ["loyalty_program"]]
            selected_demo = st.multiselect(
                "Demographics",
                options=demo_features,
                default=demo_defaults,
                label_visibility="collapsed",
            )
        
        with col2:
            st.markdown("**Purchase Behavior**")
            behavior_features = [f for f in available_features if f in [
                "avg_purchase_value", "purchase_frequency", "avg_discount_used",
                "online_purchases", "in_store_purchases", "avg_items_per_transaction",
                "avg_transaction_value", "total_sales", "total_transactions",
                "total_items_purchased", "total_discounts_received"
            ]]
            behavior_defaults = [f for f in behavior_features if f in [
                "avg_purchase_value", "purchase_frequency", "total_transactions"
            ]]
            selected_behavior = st.multiselect(
                "Behavior",
                options=behavior_features,
                default=behavior_defaults,
                label_visibility="collapsed",
            )
        
        with col3:
            st.markdown("**Engagement & Recency**")
            engagement_features = [f for f in available_features if f in [
                "avg_purchase_interval",
                "customer_support_calls", "email_subscriptions", "app_usage",
                "website_visits", "social_media_engagement",
                "total_returned_items", "total_returned_value"
            ]]
            engagement_defaults = [f for f in engagement_features if f in [
                "customer_support_calls"
            ]]
            selected_engagement = st.multiselect(
                "Engagement",
                options=engagement_features,
                default=engagement_defaults,
                label_visibility="collapsed",
            )
    
    # Combine selected features
    selected_features = selected_demo + selected_behavior + selected_engagement
    
    st.info(f"**{len(selected_features)} features selected** for model training.")
    
    # Model parameters
    with st.expander("Model Parameters", expanded=False):
        col1, col2, col3 = st.columns(3)
        with col1:
            n_estimators = st.slider("Number of Trees", 50, 300, 100, 10)
        with col2:
            max_depth = st.slider("Max Tree Depth", 3, 20, 10, 1)
        with col3:
            test_size = st.slider("Test Set Size (%)", 10, 40, 20, 5) / 100
    
    # Build model parameters dict
    model_params = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "test_size": test_size,
    }
    
    # Check if current settings match the model in session
    def settings_match_session():
        if "churn_model" not in st.session_state:
            return False
        cached_params = st.session_state.get("churn_model_params", {})
        cached_features = st.session_state.get("churn_model_features", [])
        return cached_params == model_params and sorted(cached_features) == sorted(selected_features)
    
    # Try to load cached model if needed
    if not settings_match_session() and len(selected_features) >= 2:
        cached = load_model(selected_features, n_estimators, max_depth, test_size)
        if cached is not None:
            st.session_state["churn_model"] = cached["model"]
            st.session_state["churn_X_test"] = cached["X_test"]
            st.session_state["churn_y_test"] = cached["y_test"]
            st.session_state["churn_X_train"] = cached["X_train"]
            st.session_state["churn_feature_names"] = cached["feature_names"]
            st.session_state["churn_model_source"] = "cached"
            st.session_state["churn_model_params"] = model_params.copy()
            st.session_state["churn_model_features"] = selected_features.copy()
    
    # Determine current state for UI
    has_matching_model = settings_match_session()
    
    # Show status messages
    if has_matching_model:
        if st.session_state.get("churn_model_source") == "cached":
            st.success("Using cached model from disk. Click 'Train Model' to retrain.")
    elif "churn_model" in st.session_state:
        st.warning("Settings changed. Click 'Train Model' to train with new settings.")
    
    # Train button
    if st.button("Train Model", type="primary", disabled=len(selected_features) < 2):
        if len(selected_features) < 2:
            st.error("Please select at least 2 features to train the model.")
        else:
            with st.spinner("Preparing data and training model..."):
                # Prepare data
                X, y, encoders = prepare_data(df, selected_features)
                
                # Train model
                model, X_train, X_test, y_train, y_test = train_model(
                    X, y,
                    test_size=test_size,
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                )
                
                # Store in session state
                st.session_state["churn_model"] = model
                st.session_state["churn_X_test"] = X_test
                st.session_state["churn_y_test"] = y_test
                st.session_state["churn_X_train"] = X_train
                st.session_state["churn_feature_names"] = list(X.columns)
                st.session_state["churn_model_source"] = "trained"
                st.session_state["churn_model_params"] = model_params.copy()
                st.session_state["churn_model_features"] = selected_features.copy()
                
                # Save model to disk
                save_model(
                    model=model,
                    X_train=X_train,
                    X_test=X_test,
                    y_train=y_train,
                    y_test=y_test,
                    feature_names=list(X.columns),
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    test_size=test_size,
                )
                
                st.success("Model trained and saved to disk!")
                st.rerun()
    
    # Show results if model exists
    if "churn_model" in st.session_state:
        model = st.session_state["churn_model"]
        X_test = st.session_state["churn_X_test"]
        y_test = st.session_state["churn_y_test"]
        X_train = st.session_state["churn_X_train"]
        feature_names = st.session_state["churn_feature_names"]
        
        st.markdown("---")
        
        # Evaluate model
        metrics = evaluate_model(model, X_test, y_test)
        
        # Display metrics
        st.subheader("Model Performance")
        
        col1, col2, col3, col4, col5, col6 = st.columns(6)
        col1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
        col2.metric("Precision", f"{metrics['precision']:.1%}")
        col3.metric("Recall", f"{metrics['recall']:.1%}")
        col4.metric("F1 Score", f"{metrics['f1']:.1%}")
        col5.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
        col6.metric("Avg Precision", f"{metrics['avg_precision']:.3f}")
        
        st.markdown("---")
        
        # Confusion Matrix and Feature Importance
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Confusion Matrix")
            cm_fig = create_confusion_matrix_plot(metrics["confusion_matrix"])
            st.plotly_chart(cm_fig, use_container_width=True)
        
        with col2:
            st.subheader("Feature Importance")
            importance_fig = create_feature_importance_plot(model, feature_names)
            st.plotly_chart(importance_fig, use_container_width=True)
        
        # ROC and PR Curves
        col3, col4 = st.columns(2)
        
        with col3:
            st.subheader("ROC Curve")
            roc_fig = create_roc_curve_plot(
                metrics["fpr"], metrics["tpr"], metrics["roc_auc"]
            )
            st.plotly_chart(roc_fig, use_container_width=True)
            st.caption(
                "**ROC-AUC** measures the model's ability to distinguish between classes. "
                "AUC = 1.0 is perfect, AUC = 0.5 is random."
            )
        
        with col4:
            st.subheader("Precision-Recall Curve")
            # Calculate baseline precision (proportion of positive class)
            baseline_precision = float(metrics["y_test"].sum()) / len(metrics["y_test"])
            pr_fig = create_pr_curve_plot(
                metrics["precision_curve"],
                metrics["recall_curve"],
                metrics["avg_precision"],
                baseline_precision=baseline_precision,
            )
            st.plotly_chart(pr_fig, use_container_width=True)
            st.caption(
                "**Precision-Recall** curve is especially useful for imbalanced datasets. "
                f"Baseline precision is {baseline_precision:.1%} (churn rate)."
            )
        
    else:
        st.info("Select features and click 'Train Model' to see results.")

with tab3:
    st.header("Temporal Trends")
    st.markdown(
        """
        This section clusters customers based on their purchasing behavior over time.
        Customer timelines are built from **numeric features** (aggregated monthly) and 
        **categorical features** (frequency-encoded monthly). Clustering uses 
        **TimeSeriesKMeans** with configurable distance metrics.
        """
    )
    
    st.markdown("---")
    
    # Feature Selection
    st.subheader("Feature Selection")
    st.markdown("Select which features to include in the clustering analysis:")
    
    col_feat1, col_feat2 = st.columns(2)
    
    with col_feat1:
        st.markdown("**Numeric Features** (aggregated per month)")
        all_numeric_features = ['quantity', 'unit_price', 'discount_applied', 'days_since_last_purchase']
        selected_numeric = st.multiselect(
            "Numeric features",
            options=all_numeric_features,
            default=all_numeric_features,
            help="Quantity/unit_price/discount are summed per month. Days_since_last is averaged.",
            label_visibility="collapsed",
        )
    
    with col_feat2:
        st.markdown("**Categorical Features** (frequency-encoded per month)")
        all_categorical_features = [
            'product_category', 'payment_method', 'store_location',
            'day_of_week', 'month_of_year'
        ]
        selected_categorical = st.multiselect(
            "Categorical features",
            options=all_categorical_features,
            default=['product_category', 'payment_method'],
            help="Each category value becomes a feature showing transaction count per month.",
            label_visibility="collapsed",
        )
    
    # Validate feature selection
    if len(selected_numeric) == 0 and len(selected_categorical) == 0:
        st.error("Please select at least one feature for clustering.")
        st.stop()
    
    st.markdown("---")
    
    # Clustering options
    st.subheader("Clustering Parameters")
    col_params1, col_params2, col_params3 = st.columns(3)
    with col_params1:
        n_clusters = st.number_input(
            "Number of Clusters (k)",
            min_value=2,
            max_value=10,
            value=4,
            step=1,
            help="Number of customer clusters to identify."
        )
    with col_params2:
        n_periods = st.number_input(
            "Time Periods (months)",
            min_value=6,
            max_value=36,
            value=24,
            step=1,
            help="Number of monthly periods to use for timeline analysis."
        )
    with col_params3:
        max_iter = st.number_input(
            "Max Iterations",
            min_value=5,
            max_value=50,
            value=10,
            step=5,
            help="Maximum iterations for K-means convergence."
        )
    
    # Dimensionality reduction and metric options
    col_opt1, col_opt2, col_opt3, col_opt4 = st.columns(4)
    with col_opt1:
        use_pca = st.toggle(
            "Use PCA for dimensionality reduction",
            value=False,
            help="If enabled, reduces features before clustering. "
                 "If disabled, clusters directly on multivariate time series."
        )
    with col_opt2:
        if use_pca:
            n_pca_components = st.number_input(
                "PCA Components",
                min_value=1,
                max_value=10,
                value=3,
                step=1,
                help="Number of principal components to keep. More components = more variance preserved."
            )
        else:
            n_pca_components = 1  # Not used when PCA is disabled
            st.caption("📊 Multivariate uses all features directly")
    with col_opt3:
        metric = st.selectbox(
            "Distance Metric",
            options=["dtw", "softdtw", "euclidean"],
            index=0,
            help="DTW: Dynamic Time Warping (handles temporal shifts). "
                 "Soft-DTW: Smoother, often better silhouette. "
                 "Euclidean: Faster, no temporal alignment."
        )
    with col_opt4:
        show_elbow = st.toggle(
            "Show Elbow Plot",
            value=False,
            help="Analyze different cluster counts to find optimal k. This could take several minutes to compute."
        )
    
    # Estimate total features based on selections
    # Numeric features count as 1 each
    # Categorical features expand to their unique values
    estimated_numeric_count = len(selected_numeric)
    estimated_categorical_count = 0
    categorical_unique_counts = {
        'product_category': 7,  # 7 categories
        'payment_method': 4,    # 4 payment methods
        'store_location': 5,    # 5 store locations
        'day_of_week': 7,       # 7 days
        'month_of_year': 12,    # 12 months
    }
    for cat_feat in selected_categorical:
        estimated_categorical_count += categorical_unique_counts.get(cat_feat, 5)  # default to 5 if unknown
    
    estimated_total_features = estimated_numeric_count + estimated_categorical_count
    
    # Show warning if PCA components exceed estimated features
    if use_pca and n_pca_components > estimated_total_features and estimated_total_features > 0:
        st.warning(
            f"⚠️ You selected {n_pca_components} PCA components, but your feature selection will produce ~{estimated_total_features} features. "
            f"PCA will be limited to {estimated_total_features} components maximum."
        )
    
    st.markdown("---")
    
    # Build current parameters hash
    current_params = {
        "numeric_features": tuple(sorted(selected_numeric)),
        "categorical_features": tuple(sorted(selected_categorical)),
        "n_clusters": n_clusters,
        "n_periods": n_periods,
        "max_iter": max_iter,
        "use_pca": use_pca,
        "n_pca_components": n_pca_components if use_pca else 1,
        "metric": metric,
    }
    current_params_hash = str(current_params)
    
    # Initialize session state for clustering
    if "timeline_clustering_results" not in st.session_state:
        st.session_state["timeline_clustering_results"] = None
        st.session_state["timeline_clustering_params"] = None
    
    # Check if parameters have changed
    cached_params = st.session_state.get("timeline_clustering_params")
    params_changed = cached_params != current_params_hash
    has_results = st.session_state["timeline_clustering_results"] is not None
    
    # Status and Run button
    col_status, col_button = st.columns([3, 1])
    
    with col_status:
        if has_results and not params_changed:
            st.success("✅ **Status**: Results cached for current parameters")
        elif has_results and params_changed:
            st.warning("⚠️ **Status**: Parameters changed - click 'Run Clustering' to update results")
        else:
            st.info("ℹ️ **Status**: No results yet - click 'Run Clustering' to analyze")
    
    with col_button:
        run_clustering = st.button(
            "🚀 Run Clustering",
            type="primary",
            use_container_width=True,
        )
    
    # Cached function for clustering
    @st.cache_data
    def get_timeline_clusters(df_hash, version, use_pca_flag, n_components, num_clusters, num_periods, max_iterations, distance_metric, numeric_feats, categorical_feats):
        """Cache timeline clustering results."""
        return run_timeline_clustering(
            df,
            n_clusters=num_clusters,
            max_iter=max_iterations,
            n_periods=num_periods, 
            use_pca=use_pca_flag,
            n_pca_components=n_components,
            metric=distance_metric,
            numeric_features=list(numeric_feats) if numeric_feats else [],
            categorical_features=list(categorical_feats) if categorical_feats else [],
        )
    
    @st.cache_data
    def get_elbow_plot(df_hash, version, use_pca_flag, n_components, num_periods, max_iterations, distance_metric, numeric_feats, categorical_feats):
        """Cache elbow analysis results."""
        return run_elbow_analysis(
            df,
            k_range=[2, 3, 4, 5, 6, 7, 8],
            max_iter=max_iterations, n_periods=num_periods,
            use_pca=use_pca_flag,
            n_pca_components=n_components,
            metric=distance_metric,
            numeric_features=list(numeric_feats) if numeric_feats else [],
            categorical_features=list(categorical_feats) if categorical_feats else [],
        )
    
    # Use hash of df shape and features to cache (version forces cache invalidation on code changes)
    df_hash = f"{len(df)}_{df['customer_id'].nunique()}"
    features_hash = f"{','.join(sorted(selected_numeric))}_{','.join(sorted(selected_categorical))}"
    cache_version = "v10_button_trigger"
    
    # Run clustering when button pressed
    if run_clustering:
        with st.spinner("Clustering customer timelines..."):
            results = get_timeline_clusters(
                df_hash, cache_version + features_hash, use_pca, n_pca_components, n_clusters, n_periods, max_iter, metric,
                tuple(selected_numeric), tuple(selected_categorical)
            )
            st.session_state["timeline_clustering_results"] = results
            st.session_state["timeline_clustering_params"] = current_params_hash
        st.rerun()
    
    # Show elbow plot if requested (independent of main clustering)
    if show_elbow:
        st.subheader("🔍 Elbow Analysis: Finding Optimal k")
        with st.spinner("Computing elbow plot (this may take a moment)..."):
            elbow_fig = get_elbow_plot(
                df_hash, cache_version + features_hash, use_pca, n_pca_components, n_periods, max_iter, metric,
                tuple(selected_numeric), tuple(selected_categorical)
            )
        st.plotly_chart(elbow_fig, use_container_width=True)
        st.caption("**Tip**: Look for the 'elbow' in the blue inertia curve, or choose k with highest silhouette (green).")
        st.markdown("---")
    
    # Display results if available
    if st.session_state["timeline_clustering_results"] is None:
        st.info("👆 Configure parameters above and click **Run Clustering** to see results.")
        st.stop()
    
    # Unpack results (handle 8-tuple format)
    results = st.session_state["timeline_clustering_results"]
    if len(results) == 8:
        cluster_plot, summary_table, labels, explained_variance, feature_names, eval_metrics, timelines, actual_pca_components = results
    
    # Display results summary
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        if explained_variance is not None:
            st.info(f"📊 **PCA Variance**: {explained_variance:.1%}")
        else:
            st.info("📊 **Mode**: Multivariate")
    with col2:
        st.info(f"🔢 **Features**: {len(feature_names)}")
    with col3:
        st.info(f"📅 **Periods**: {n_periods} months")
    with col4:
        st.info(f"🎯 **Clusters**: {n_clusters}")
    with col5:
        if use_pca and actual_pca_components is not None:
            st.info(f"📐 **PCA**: {actual_pca_components} comp")
        else:
            st.info(f"📏 **Metric**: {metric}")
    
    # Display evaluation metrics
    st.subheader("Clustering Quality Metrics")
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        silhouette = eval_metrics.get('silhouette_score')
        if silhouette is not None:
            # Color based on quality: >0.5 good, 0.25-0.5 fair, <0.25 poor
            if silhouette > 0.5:
                st.success(f"**Silhouette Score**: {silhouette:.3f} (Good)")
            elif silhouette > 0.25:
                st.warning(f"**Silhouette Score**: {silhouette:.3f} (Fair)")
            else:
                st.error(f"**Silhouette Score**: {silhouette:.3f} (Poor)")
            st.caption("Range: -1 to 1. Higher = better cluster separation. No ground truth needed.")
        else:
            st.info("Silhouette Score: N/A")
    
    with col_m2:
        nmi = eval_metrics.get('nmi_score')
        if nmi is not None:
            # Color based on quality: >0.5 good, 0.25-0.5 fair, <0.25 poor
            if nmi > 0.5:
                st.success(f"**NMI Score**: {nmi:.3f} (Good)")
            elif nmi > 0.25:
                st.warning(f"**NMI Score**: {nmi:.3f} (Fair)")
            else:
                st.error(f"**NMI Score**: {nmi:.3f} (Poor)")
            st.caption("Range: 0 to 1. Higher = better match with archetypes (ground truth).")
        else:
            st.info("NMI Score: N/A (no archetype labels)")
    
    st.markdown("---")
    
    # Show feature names in expander
    with st.expander("View all features used in clustering"):
        # Split into numeric and categorical
        # Numeric features are those without underscores, plus known numeric features with underscores
        known_numeric = ['unit_price', 'discount_applied', 'days_since_last_purchase']
        numeric = [f for f in feature_names if '_' not in f or f in known_numeric]
        categorical = [f for f in feature_names if f not in numeric]
        
        st.markdown("**Numeric features (aggregated per month):**")
        st.write(", ".join(numeric))
        
        st.markdown("**Categorical features (frequency-encoded per month):**")
        st.write(", ".join(categorical))
    
    # Display cluster plot
    st.subheader("Customer Timeline Clusters")
    if use_pca:
        st.markdown(
            """
            Each subplot shows customer behavioral patterns over time (PCA-reduced) for a cluster.
            - **Faint lines**: Individual customer timelines (sampled)
            - **Bold line with markers**: Cluster centroid (average pattern)
            """
        )
    else:
        st.markdown(
            """
            Each subplot shows customer behavioral patterns over time for a cluster.
            The y-axis shows the mean of all normalized features.
            - **Faint lines**: Individual customer timelines (sampled)
            - **Bold line with markers**: Cluster centroid (average pattern)
            """
        )
    st.plotly_chart(cluster_plot, use_container_width=True)
    
    st.markdown("---")
    
    # Display summary table
    st.subheader("Cluster Feature Summary")
    st.markdown(
        """
        Key demographic and behavioral characteristics of each cluster:
        """
    )
    st.dataframe(
        summary_table,
        use_container_width=True,
        hide_index=True,
    )
    
    st.markdown("---")
    
    # Feature Importance Analysis
    st.subheader("🔍 Feature Importance Analysis")
    st.markdown(
        """
        Analyze which features are most discriminative for the clustering results.
        This helps identify which features contribute most to cluster separation.
        """
    )
    
    show_feature_importance = st.toggle(
        "Show Feature Importance Analysis",
        value=False,
        help="Compute and display feature importance using multiple methods."
    )
    
    if show_feature_importance:
        importance_method = st.selectbox(
            "Importance Method",
            options=["All Methods (Combined)", "ANOVA F-Statistic", "Variance Ratio", "Mutual Information", "Random Forest"],
            index=0,
            help="Choose which method to use for computing feature importance."
        )
        
        with st.spinner("Computing feature importance..."):
            # Compute importance based on method
            if importance_method == "All Methods (Combined)":
                importance_df = compute_all_feature_importance(timelines, labels, feature_names)
                method_key = "all"
            elif importance_method == "ANOVA F-Statistic":
                importance_df = compute_feature_importance_anova(timelines, labels, feature_names)
                method_key = "anova"
            elif importance_method == "Variance Ratio":
                importance_df = compute_feature_importance_variance_ratio(timelines, labels, feature_names)
                method_key = "variance"
            elif importance_method == "Mutual Information":
                importance_df = compute_feature_importance_mutual_info(timelines, labels, feature_names)
                method_key = "mutual_info"
            else:  # Random Forest
                importance_df = compute_feature_importance_random_forest(timelines, labels, feature_names)
                method_key = "random_forest"
        
        # Display importance plot
        importance_fig = create_timeline_feature_importance_plot(importance_df, method=method_key)
        st.plotly_chart(importance_fig, use_container_width=True)
        
        # Show details in expander
        with st.expander("View detailed importance scores"):
            st.dataframe(importance_df, use_container_width=True, hide_index=True)
            
            if method_key == "all":
                st.markdown(
                    """
                    **Column Descriptions:**
                    - **f_statistic**: ANOVA F-statistic (higher = more between-cluster variance)
                    - **variance_ratio**: Between/Within cluster variance ratio (higher = better separation)
                    - **mutual_info**: Mutual information with cluster labels (higher = more predictive)
                    - **rf_importance**: Random Forest feature importance (higher = more important for classification)
                    - **avg_rank**: Average rank across all methods (lower = more important overall)
                    """
                )
        
        # Recommendations
        st.markdown("---")
        st.markdown("**💡 Recommendations:**")
        if method_key == "all":
            top_features = importance_df.head(5)['feature'].tolist()
            bottom_features = importance_df.tail(3)['feature'].tolist()
        else:
            top_features = importance_df.head(5)['feature'].tolist()
            bottom_features = importance_df.tail(3)['feature'].tolist()
        
        st.success(f"**Most discriminative features:** {', '.join(top_features)}")
        st.warning(f"**Least discriminative features:** {', '.join(bottom_features)}")
        st.info("Consider removing least discriminative features to potentially improve silhouette score.")
