"""Churn prediction model module using Random Forest classifier."""

import pandas as pd
import numpy as np
import hashlib
import json
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
)
import plotly.figure_factory as ff
import plotly.graph_objects as go


# Model storage directory
MODELS_DIR = Path(__file__).parent.parent / "models"


# Default features for churn prediction
DEFAULT_CHURN_FEATURES = [
    # Demographics
    "age",
    "gender",
    "income_bracket",
    "number_of_children",
    "education_level",
    "marital_status",
    # Geographic
    "customer_state",
    # Loyalty & Membership
    "loyalty_program",
    "membership_years",
    # Purchase Behavior
    "avg_purchase_value",
    "purchase_frequency",
    "avg_discount_used",
    "online_purchases",
    "in_store_purchases",
    "avg_items_per_transaction",
    "avg_transaction_value",
    # Sales Metrics
    "total_sales",
    "total_transactions",
    "total_items_purchased",
    "total_discounts_received",
    # Returns
    "total_returned_items",
    "total_returned_value",
    # Recency & Engagement
    "avg_purchase_interval",
    # Customer Interaction
    "customer_support_calls",
    "email_subscriptions",
    "app_usage",
    "website_visits",
    "social_media_engagement",
]

# Categorical features that need encoding
CATEGORICAL_FEATURES = [
    "gender",
    "income_bracket",
    "loyalty_program",
    "purchase_frequency",
    "email_subscriptions",
    "app_usage",
    "social_media_engagement",
    "education_level",
    "marital_status",
    "customer_state",
]


def get_available_features(df: pd.DataFrame) -> list[str]:
    """Get list of available features from the dataframe that can be used for modeling.
    
    Args:
        df: DataFrame with customer data.
        
    Returns:
        List of feature column names available in the dataframe.
    """
    available = []
    for feature in DEFAULT_CHURN_FEATURES:
        if feature in df.columns:
            available.append(feature)
    return available


def prepare_data(
    df: pd.DataFrame,
    selected_features: list[str],
    target_col: str = "churned",
) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Prepare data for model training.
    
    Args:
        df: DataFrame with customer data.
        selected_features: List of feature columns to use.
        target_col: Name of the target column.
        
    Returns:
        Tuple of (X features DataFrame, y target Series, encoders dict).
    """
    # Get the latest transaction for each customer based on transaction_date
    df_sorted = df.sort_values('transaction_date', ascending=False)
    customers = df_sorted.drop_duplicates(subset=["customer_id"], keep='first').copy()
    
    # Filter to only selected features that exist
    available_features = [f for f in selected_features if f in customers.columns]
    
    # Create feature matrix
    X = customers[available_features].copy()
    
    # Encode target variable
    y = customers[target_col].map({"Yes": 1, "No": 0})
    
    # Store encoders for later use
    encoders = {}
    
    # Encode categorical features
    for col in available_features:
        if col in CATEGORICAL_FEATURES and X[col].dtype == "object":
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            encoders[col] = le
    
    # Handle missing values
    X = X.fillna(X.median(numeric_only=True))
    
    return X, y, encoders


def train_model(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 100,
    max_depth: int | None = 10,
) -> tuple[RandomForestClassifier, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Train a Random Forest classifier for churn prediction.
    
    Args:
        X: Feature matrix.
        y: Target variable.
        test_size: Fraction of data to hold out for testing.
        random_state: Random seed for reproducibility.
        n_estimators: Number of trees in the forest.
        max_depth: Maximum depth of trees.
        
    Returns:
        Tuple of (trained model, X_train, X_test, y_train, y_test).
    """
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Train model with balanced class weights to improve recall
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    
    return model, X_train, X_test, y_train, y_test


def evaluate_model(
    model: RandomForestClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """Evaluate the trained model on test data.
    
    Args:
        model: Trained Random Forest classifier.
        X_test: Test features.
        y_test: Test target.
        
    Returns:
        Dictionary with evaluation metrics including ROC and PR curve data.
    """
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]  # Probability of positive class (churned)
    
    # Calculate ROC curve
    fpr, tpr, roc_thresholds = roc_curve(y_test, y_prob)
    roc_auc = roc_auc_score(y_test, y_prob)
    
    # Calculate Precision-Recall curve
    precision_curve, recall_curve, pr_thresholds = precision_recall_curve(y_test, y_prob)
    avg_precision = average_precision_score(y_test, y_prob)
    
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "y_pred": y_pred,
        "y_test": y_test,
        "y_prob": y_prob,
        # ROC curve data
        "roc_auc": roc_auc,
        "fpr": fpr,
        "tpr": tpr,
        # PR curve data
        "avg_precision": avg_precision,
        "precision_curve": precision_curve,
        "recall_curve": recall_curve,
    }
    
    return metrics


def create_confusion_matrix_plot(cm: np.ndarray) -> go.Figure:
    """Create a confusion matrix visualization using Plotly.
    
    Args:
        cm: Confusion matrix array.
        
    Returns:
        Plotly figure object.
    """
    labels = ["Not Churned", "Churned"]
    
    # Create annotated heatmap
    fig = ff.create_annotated_heatmap(
        z=cm,
        x=labels,
        y=labels,
        colorscale="Blues",
        showscale=True,
    )
    
    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted",
        yaxis_title="Actual",
        height=400,
    )
    
    # Reverse y-axis to have "Not Churned" at top
    fig.update_yaxes(autorange="reversed")
    
    return fig


def create_roc_curve_plot(fpr: np.ndarray, tpr: np.ndarray, roc_auc: float) -> go.Figure:
    """Create a ROC curve visualization using Plotly.
    
    Args:
        fpr: False positive rate values.
        tpr: True positive rate values.
        roc_auc: Area under the ROC curve.
        
    Returns:
        Plotly figure object.
    """
    fig = go.Figure()
    
    # Add ROC curve
    fig.add_trace(go.Scatter(
        x=fpr,
        y=tpr,
        mode='lines',
        name=f'ROC Curve (AUC = {roc_auc:.3f})',
        line=dict(color='#1f77b4', width=2),
        fill='tozeroy',
        fillcolor='rgba(31, 119, 180, 0.2)',
    ))
    
    # Add diagonal reference line (random classifier)
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode='lines',
        name='Random Classifier',
        line=dict(color='gray', width=1, dash='dash'),
    ))
    
    fig.update_layout(
        title=f"ROC Curve (AUC = {roc_auc:.3f})",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        xaxis=dict(range=[0, 1], constrain='domain'),
        yaxis=dict(range=[0, 1.05], scaleanchor='x', scaleratio=1),
        height=400,
        legend=dict(
            yanchor="bottom",
            y=0.02,
            xanchor="right",
            x=0.98,
        ),
    )
    
    return fig


def create_pr_curve_plot(
    precision_curve: np.ndarray,
    recall_curve: np.ndarray,
    avg_precision: float,
    baseline_precision: float = None,
) -> go.Figure:
    """Create a Precision-Recall curve visualization using Plotly.
    
    Args:
        precision_curve: Precision values at different thresholds.
        recall_curve: Recall values at different thresholds.
        avg_precision: Average precision score.
        baseline_precision: Baseline precision (proportion of positive class).
        
    Returns:
        Plotly figure object.
    """
    fig = go.Figure()
    
    # Add PR curve
    fig.add_trace(go.Scatter(
        x=recall_curve,
        y=precision_curve,
        mode='lines',
        name=f'PR Curve (AP = {avg_precision:.3f})',
        line=dict(color='#2ca02c', width=2),
        fill='tozeroy',
        fillcolor='rgba(44, 160, 44, 0.2)',
    ))
    
    # Add baseline (random classifier) if provided
    if baseline_precision is not None:
        fig.add_trace(go.Scatter(
            x=[0, 1],
            y=[baseline_precision, baseline_precision],
            mode='lines',
            name=f'Baseline ({baseline_precision:.2%})',
            line=dict(color='gray', width=1, dash='dash'),
        ))
    
    fig.update_layout(
        title=f"Precision-Recall Curve (AP = {avg_precision:.3f})",
        xaxis_title="Recall",
        yaxis_title="Precision",
        xaxis=dict(range=[0, 1], constrain='domain'),
        yaxis=dict(range=[0, 1.05]),
        height=400,
        legend=dict(
            yanchor="bottom",
            y=0.02,
            xanchor="left",
            x=0.02,
        ),
    )
    
    return fig


def create_feature_importance_plot(
    model: RandomForestClassifier,
    feature_names: list[str],
) -> go.Figure:
    """Create a feature importance bar chart.
    
    Args:
        model: Trained Random Forest classifier.
        feature_names: List of feature names.
        
    Returns:
        Plotly figure object.
    """
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    # Get top 15 features
    top_n = min(15, len(feature_names))
    top_indices = indices[:top_n]
    
    fig = go.Figure(go.Bar(
        x=[importances[i] for i in top_indices],
        y=[feature_names[i] for i in top_indices],
        orientation="h",
        marker_color="#99D6FF",
    ))
    
    fig.update_layout(
        title="Feature Importance (Random Forest)",
        xaxis_title="Importance",
        yaxis_title="Feature",
        height=450,
        yaxis=dict(autorange="reversed"),
    )
    
    return fig


def get_model_hash(
    features: list[str],
    n_estimators: int,
    max_depth: int,
    test_size: float,
) -> str:
    """Generate a unique hash for model parameters.
    
    Args:
        features: List of feature names used in the model.
        n_estimators: Number of trees in the forest.
        max_depth: Maximum depth of trees.
        test_size: Fraction of data held out for testing.
        
    Returns:
        MD5 hash string representing the model configuration.
    """
    config = {
        "features": sorted(features),
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "test_size": test_size,
    }
    config_str = json.dumps(config, sort_keys=True)
    return hashlib.md5(config_str.encode()).hexdigest()[:12]


def save_model(
    model: RandomForestClassifier,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    feature_names: list[str],
    n_estimators: int,
    max_depth: int,
    test_size: float,
) -> str:
    """Save a trained model and its metadata to disk.
    
    Args:
        model: Trained Random Forest classifier.
        X_train: Training features.
        X_test: Test features.
        y_train: Training target.
        y_test: Test target.
        feature_names: List of feature names.
        n_estimators: Number of trees used.
        max_depth: Max tree depth used.
        test_size: Test size fraction used.
        
    Returns:
        Path to saved model file.
    """
    MODELS_DIR.mkdir(exist_ok=True)
    
    model_hash = get_model_hash(feature_names, n_estimators, max_depth, test_size)
    model_path = MODELS_DIR / f"churn_model_{model_hash}.joblib"
    
    # Save model and all related data
    model_data = {
        "model": model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_names,
        "config": {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "test_size": test_size,
        },
    }
    
    joblib.dump(model_data, model_path)
    return str(model_path)


def load_model(
    features: list[str],
    n_estimators: int,
    max_depth: int,
    test_size: float,
) -> dict | None:
    """Load a previously trained model if it exists with matching parameters.
    
    Args:
        features: List of feature names.
        n_estimators: Number of trees in the forest.
        max_depth: Maximum depth of trees.
        test_size: Fraction of data held out for testing.
        
    Returns:
        Dictionary with model data if found, None otherwise.
    """
    model_hash = get_model_hash(features, n_estimators, max_depth, test_size)
    model_path = MODELS_DIR / f"churn_model_{model_hash}.joblib"
    
    if model_path.exists():
        try:
            return joblib.load(model_path)
        except Exception:
            return None
    return None


def list_saved_models() -> list[dict]:
    """List all saved models with their configurations.
    
    Returns:
        List of dictionaries with model info.
    """
    if not MODELS_DIR.exists():
        return []
    
    models = []
    for model_file in MODELS_DIR.glob("churn_model_*.joblib"):
        try:
            data = joblib.load(model_file)
            models.append({
                "path": str(model_file),
                "features": data.get("feature_names", []),
                "config": data.get("config", {}),
            })
        except Exception:
            continue
    return models
