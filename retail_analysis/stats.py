"""Statistics and data loading utilities for retail analysis."""
import pandas as pd
from pathlib import Path


def load_data(data_path: str | Path | None = None) -> pd.DataFrame:
    """Load the retail data CSV.
    
    Args:
        data_path: Path to the CSV file. If None, uses default location.
        
    Returns:
        DataFrame with retail data.
    """
    if data_path is None:
        # Default to data/synthetic_retail_data.csv relative to project root
        data_path = Path(__file__).parent.parent / "data" / "synthetic_retail_data.csv"
    
    return pd.read_csv(data_path)


def get_unique_customers(df: pd.DataFrame) -> pd.DataFrame:
    """Get unique customers with their basic info.
    
    Args:
        df: Full retail DataFrame.
        
    Returns:
        DataFrame with unique customers and their demographic info.
    """
    customer_cols = [
        "customer_id", "age", "gender", "income_bracket", "loyalty_program",
        "membership_years", "churned", "marital_status", "number_of_children",
        "education_level", "occupation", "customer_city", "customer_state"
    ]
    # Get columns that exist in the dataframe
    existing_cols = [c for c in customer_cols if c in df.columns]
    return df[existing_cols].drop_duplicates(subset=["customer_id"])


def compute_aggregate_stats(df: pd.DataFrame) -> dict:
    """Compute aggregate statistics about the dataset.
    
    Args:
        df: Full retail DataFrame.
        
    Returns:
        Dictionary with aggregate statistics.
    """
    unique_customers = df["customer_id"].nunique()
    
    df_sorted = df.sort_values('transaction_date', ascending=False)
    customers = df_sorted.drop_duplicates(subset=["customer_id"], keep='first').copy()
    
    # Age range distribution
    age_bins = [0, 25, 35, 45, 55, 65, 100]
    age_labels = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    customer_ages = customers["age"]
    age_distribution = pd.cut(customer_ages, bins=age_bins, labels=age_labels).value_counts().sort_index()
    
    # Churn statistics
    df_sorted = df.sort_values('transaction_date', ascending=False)
    customer_churn = customers["churned"]
    churn_rate = (customer_churn == "Yes").sum() / len(customer_churn) * 100
    
    # Gender distribution
    gender_distribution = customers["gender"].value_counts()
    
    # Income bracket distribution
    income_distribution = customers["income_bracket"].value_counts()
    
    # Loyalty program stats
    loyalty_stats = customers["loyalty_program"].value_counts()
    loyalty_rate = (loyalty_stats.get("Yes", 0) / unique_customers) * 100
    
    # Transaction stats
    total_transactions = df["transaction_id"].nunique()
    avg_transactions_per_customer = total_transactions / unique_customers
    
    # Product category distribution
    category_distribution = df["product_category"].value_counts()
    
    # Store location distribution
    store_distribution = df["store_location"].value_counts()
    
    return {
        "unique_customers": unique_customers,
        "total_transactions": total_transactions,
        "avg_transactions_per_customer": round(avg_transactions_per_customer, 2),
        "churn_rate": round(churn_rate, 2),
        "loyalty_rate": round(loyalty_rate, 2),
        "age_distribution": age_distribution,
        "gender_distribution": gender_distribution,
        "income_distribution": income_distribution,
        "category_distribution": category_distribution,
        "store_distribution": store_distribution,
    }


def get_customer_details(df: pd.DataFrame, customer_id: int) -> dict:
    """Get detailed information for a specific customer.
    
    Args:
        df: Full retail DataFrame.
        customer_id: The customer ID to look up.
        
    Returns:
        Dictionary with customer details.
    """
    customer_data = df[df["customer_id"] == customer_id]
    df_sorted = customer_data.sort_values('transaction_date', ascending=False)
    
    if df_sorted.empty:
        return {}
    
    first_row = df_sorted.iloc[0]
    
    return {
        "customer_id": customer_id,
        "age": first_row["age"],
        "gender": first_row["gender"],
        "income_bracket": first_row["income_bracket"],
        "loyalty_program": first_row["loyalty_program"],
        "membership_years": first_row["membership_years"],
        "churned": first_row["churned"],
        "marital_status": first_row["marital_status"],
        "number_of_children": first_row["number_of_children"],
        "education_level": first_row["education_level"],
        "occupation": first_row["occupation"],
        "customer_city": first_row["customer_city"],
        "customer_state": first_row["customer_state"],
        "preferred_store": first_row["preferred_store"],
        "total_transactions": len(customer_data),
        "total_sales": customer_data["total_sales"].iloc[0] if "total_sales" in customer_data else None,
        "online_purchases": first_row.get("online_purchases"),
        "in_store_purchases": first_row.get("in_store_purchases"),
        "avg_purchase_value": first_row.get("avg_purchase_value"),
        "days_since_last_purchase": first_row.get("days_since_last_purchase"),
    }
