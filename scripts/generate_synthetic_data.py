"""Generate synthetic retail dataset with customer archetypes for clustering analysis.

This script creates a synthetic dataset of 1000 customers, each with 15-25 transactions,
with built-in clustering patterns based on 4 distinct customer archetypes.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)

# Configuration
NUM_CUSTOMERS = 1000
MIN_TRANSACTIONS = 15
MAX_TRANSACTIONS = 25

# Define the 4 customer archetypes with their characteristic distributions
ARCHETYPES = {
    "budget_conscious": {
        # Young to middle-aged, lower income, high discount usage, frequent small purchases
        "weight": 0.25,
        "age_range": (22, 40),
        "income_bracket": ["Low", "Medium"],
        "income_weights": [0.7, 0.3],
        "gender_weights": {"Male": 0.45, "Female": 0.45, "Other": 0.1},
        "loyalty_program": 0.3,  # 30% chance of loyalty
        "membership_years_range": (0, 8),
        "churn_rate": 0.25,
        "education": ["High School", "Bachelor's"],
        "education_weights": [0.6, 0.4],
        "avg_purchase_value_range": (15, 80),
        "purchase_frequency": ["Weekly", "Daily"],
        "frequency_weights": [0.6, 0.4],
        "avg_discount_used_range": (0.15, 0.35),
        "online_ratio": 0.7,  # Prefers online for deals
        "product_categories": ["Groceries", "Clothing", "Home & Garden"],
        "category_weights": [0.5, 0.3, 0.2],
        "unit_price_range": (5, 50),
        "quantity_range": (1, 5),
        "support_calls_range": (0, 8),
        "app_usage": ["High", "Medium"],
        "app_usage_weights": [0.6, 0.4],
        "social_media_engagement": ["Medium", "High"],
        "social_weights": [0.5, 0.5],
        # States with lower cost of living, more price-sensitive markets
        "states": ["Texas", "Florida", "Illinois"],
        "state_weights": [0.4, 0.35, 0.25],
        # TEMPORAL BEHAVIOR PATTERNS - how features evolve over time
        "temporal_patterns": {
            # Purchase frequency increases during sale seasons (months 1, 6, 11, 12)
            "quantity_monthly_multiplier": [1.3, 1.0, 0.9, 0.9, 1.0, 1.4, 0.8, 0.8, 1.0, 1.0, 1.5, 1.6],
            # Hunt for deals - discount seeking increases over time
            "discount_monthly_boost": [0.05, 0.02, 0.0, 0.0, 0.02, 0.08, 0.0, 0.0, 0.02, 0.03, 0.10, 0.12],
            # Lower unit prices as they seek deals
            "unit_price_monthly_multiplier": [0.85, 0.95, 1.0, 1.0, 0.95, 0.80, 1.0, 1.0, 0.95, 0.90, 0.75, 0.70],
            # Prefers weekdays for shopping (less crowds, more deals)
            "preferred_days": [0, 1, 2, 3, 4],  # Mon-Fri
            "day_weights": [0.2, 0.2, 0.2, 0.2, 0.15, 0.03, 0.02],
            # Prefers online (consistent)
            "store_location_weights": {"Downtown": 0.15, "Mall Plaza": 0.10, "Westside Center": 0.25, "Harbor District": 0.25, "Tech Park": 0.25},
            # Payment: prefers debit/cash
            "payment_weights": {"Credit Card": 0.15, "Debit Card": 0.45, "PayPal": 0.25, "Cash": 0.15},
            # Shopping hours: flexible, often late evening online
            "hour_weights": {8: 0.02, 9: 0.03, 10: 0.05, 11: 0.05, 12: 0.08, 13: 0.08, 14: 0.08, 15: 0.08, 16: 0.08, 17: 0.08, 18: 0.10, 19: 0.12, 20: 0.10, 21: 0.05},
            # Days between purchases - shorter intervals
            "purchase_interval_range": (3, 14),
        },
    },
    "premium_loyalist": {
        # Middle-aged to older, high income, loyal, high-value purchases, low churn
        "weight": 0.20,
        "age_range": (35, 65),
        "income_bracket": ["High"],
        "income_weights": [1.0],
        "gender_weights": {"Male": 0.48, "Female": 0.48, "Other": 0.04},
        "loyalty_program": 0.95,  # Almost always in loyalty program
        "membership_years_range": (5, 25),
        "churn_rate": 0.05,
        "education": ["Bachelor's", "Master's", "PhD"],
        "education_weights": [0.3, 0.5, 0.2],
        "avg_purchase_value_range": (150, 500),
        "purchase_frequency": ["Weekly", "Monthly"],
        "frequency_weights": [0.7, 0.3],
        "avg_discount_used_range": (0.0, 0.10),
        "online_ratio": 0.4,  # Prefers in-store experience
        "product_categories": ["Electronics", "Sports & Outdoors", "Beauty & Health"],
        "category_weights": [0.4, 0.35, 0.25],
        "unit_price_range": (50, 500),
        "quantity_range": (1, 3),
        "support_calls_range": (0, 2),
        "app_usage": ["Medium", "Low"],
        "app_usage_weights": [0.6, 0.4],
        "social_media_engagement": ["Low", "Medium"],
        "social_weights": [0.7, 0.3],
        # Affluent states with high-income professionals
        "states": ["California", "New York", "Massachusetts"],
        "state_weights": [0.45, 0.35, 0.20],
        # TEMPORAL BEHAVIOR PATTERNS - steady, consistent high-value
        "temporal_patterns": {
            # Consistent purchasing, slight holiday uptick
            "quantity_monthly_multiplier": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.1, 1.2],
            # Rarely uses discounts
            "discount_monthly_boost": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            # High unit prices, consistent
            "unit_price_monthly_multiplier": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.1, 1.15],
            # Prefers weekends for leisure shopping
            "preferred_days": [5, 6],  # Sat-Sun
            "day_weights": [0.08, 0.08, 0.10, 0.10, 0.12, 0.26, 0.26],
            # Prefers premium locations (Downtown, Mall Plaza)
            "store_location_weights": {"Downtown": 0.40, "Mall Plaza": 0.35, "Westside Center": 0.10, "Harbor District": 0.10, "Tech Park": 0.05},
            # Payment: Credit card for rewards
            "payment_weights": {"Credit Card": 0.70, "Debit Card": 0.15, "PayPal": 0.10, "Cash": 0.05},
            # Shopping hours: mid-day, civilized hours
            "hour_weights": {8: 0.01, 9: 0.02, 10: 0.10, 11: 0.15, 12: 0.15, 13: 0.15, 14: 0.15, 15: 0.12, 16: 0.08, 17: 0.04, 18: 0.02, 19: 0.01, 20: 0.0, 21: 0.0},
            # Days between purchases - regular intervals
            "purchase_interval_range": (7, 21),
        },
    },
    "occasional_browser": {
        # Mixed age, medium income, infrequent purchases, moderate churn risk
        "weight": 0.30,
        "age_range": (25, 55),
        "income_bracket": ["Low", "Medium", "High"],
        "income_weights": [0.2, 0.6, 0.2],
        "gender_weights": {"Male": 0.4, "Female": 0.5, "Other": 0.1},
        "loyalty_program": 0.15,
        "membership_years_range": (0, 12),
        "churn_rate": 0.40,
        "education": ["High School", "Bachelor's", "Master's"],
        "education_weights": [0.3, 0.5, 0.2],
        "avg_purchase_value_range": (30, 150),
        "purchase_frequency": ["Monthly", "Yearly"],
        "frequency_weights": [0.6, 0.4],
        "avg_discount_used_range": (0.05, 0.20),
        "online_ratio": 0.5,
        "product_categories": ["Clothing", "Beauty & Health", "Books & Media"],
        "category_weights": [0.4, 0.35, 0.25],
        "unit_price_range": (15, 150),
        "quantity_range": (1, 4),
        "support_calls_range": (0, 5),
        "app_usage": ["Low", "Medium"],
        "app_usage_weights": [0.7, 0.3],
        "social_media_engagement": ["Medium", "Low"],
        "social_weights": [0.5, 0.5],
        # Mix of suburban/spread out states
        "states": ["Florida", "Texas", "Illinois", "Colorado"],
        "state_weights": [0.30, 0.30, 0.20, 0.20],
        # TEMPORAL BEHAVIOR PATTERNS - sporadic, declining engagement
        "temporal_patterns": {
            # Very seasonal - only buys during major events
            "quantity_monthly_multiplier": [0.5, 0.4, 0.6, 0.5, 0.8, 0.4, 0.3, 0.4, 0.6, 0.5, 1.2, 1.5],
            # Moderate discount usage
            "discount_monthly_boost": [0.02, 0.01, 0.02, 0.01, 0.03, 0.02, 0.01, 0.01, 0.02, 0.02, 0.05, 0.06],
            # Variable unit prices
            "unit_price_monthly_multiplier": [0.9, 0.85, 0.95, 0.9, 1.0, 0.85, 0.8, 0.85, 0.95, 0.9, 1.1, 1.2],
            # No strong day preference
            "preferred_days": [0, 1, 2, 3, 4, 5, 6],
            "day_weights": [0.12, 0.12, 0.12, 0.12, 0.14, 0.19, 0.19],
            # Even distribution across stores
            "store_location_weights": {"Downtown": 0.20, "Mall Plaza": 0.25, "Westside Center": 0.20, "Harbor District": 0.20, "Tech Park": 0.15},
            # Mixed payment methods
            "payment_weights": {"Credit Card": 0.35, "Debit Card": 0.30, "PayPal": 0.20, "Cash": 0.15},
            # Variable hours
            "hour_weights": {8: 0.03, 9: 0.05, 10: 0.08, 11: 0.08, 12: 0.10, 13: 0.10, 14: 0.10, 15: 0.10, 16: 0.10, 17: 0.08, 18: 0.08, 19: 0.05, 20: 0.03, 21: 0.02},
            # Days between purchases - long, irregular intervals
            "purchase_interval_range": (14, 60),
        },
    },
    "tech_enthusiast": {
        # Younger, medium-high income, tech-focused, high online activity
        "weight": 0.25,
        "age_range": (18, 38),
        "income_bracket": ["Medium", "High"],
        "income_weights": [0.4, 0.6],
        "gender_weights": {"Male": 0.6, "Female": 0.35, "Other": 0.05},
        "loyalty_program": 0.60,
        "membership_years_range": (1, 15),
        "churn_rate": 0.15,
        "education": ["Bachelor's", "Master's", "PhD"],
        "education_weights": [0.5, 0.35, 0.15],
        "avg_purchase_value_range": (80, 350),
        "purchase_frequency": ["Weekly", "Daily"],
        "frequency_weights": [0.5, 0.5],
        "avg_discount_used_range": (0.05, 0.15),
        "online_ratio": 0.85,  # Strongly prefers online
        "product_categories": ["Electronics", "Books & Media", "Sports & Outdoors"],
        "category_weights": [0.6, 0.25, 0.15],
        "unit_price_range": (30, 400),
        "quantity_range": (1, 3),
        "support_calls_range": (0, 3),
        "app_usage": ["High"],
        "app_usage_weights": [1.0],
        "social_media_engagement": ["High", "Medium"],
        "social_weights": [0.7, 0.3],
        # Tech hub states
        "states": ["California", "Washington", "Colorado", "Massachusetts"],
        "state_weights": [0.40, 0.30, 0.15, 0.15],
        # TEMPORAL BEHAVIOR PATTERNS - tech release cycles, growing engagement
        "temporal_patterns": {
            # Spikes during tech release months (Mar, Jun, Sep, Nov)
            "quantity_monthly_multiplier": [0.9, 0.8, 1.4, 1.0, 0.9, 1.3, 0.8, 0.9, 1.5, 1.0, 1.4, 1.2],
            # Low discount usage (willing to pay full price for new tech)
            "discount_monthly_boost": [0.0, 0.0, 0.0, 0.01, 0.01, 0.0, 0.02, 0.02, 0.0, 0.01, 0.0, 0.01],
            # High unit prices during release months
            "unit_price_monthly_multiplier": [1.0, 0.95, 1.3, 1.1, 1.0, 1.25, 0.95, 1.0, 1.35, 1.1, 1.3, 1.15],
            # Any day works, slight weekday preference
            "preferred_days": [0, 1, 2, 3, 4],
            "day_weights": [0.16, 0.16, 0.16, 0.16, 0.16, 0.10, 0.10],
            # Prefers Tech Park, online-friendly locations
            "store_location_weights": {"Downtown": 0.10, "Mall Plaza": 0.15, "Westside Center": 0.15, "Harbor District": 0.15, "Tech Park": 0.45},
            # Digital payments
            "payment_weights": {"Credit Card": 0.35, "Debit Card": 0.20, "PayPal": 0.40, "Cash": 0.05},
            # Late night shopping (after work/school)
            "hour_weights": {8: 0.01, 9: 0.02, 10: 0.03, 11: 0.04, 12: 0.06, 13: 0.06, 14: 0.06, 15: 0.06, 16: 0.08, 17: 0.10, 18: 0.12, 19: 0.14, 20: 0.12, 21: 0.10},
            # Days between purchases - moderate, consistent
            "purchase_interval_range": (5, 18),
        },
    },
}

# Constant choices
STORE_LOCATIONS = ["Downtown", "Mall Plaza", "Westside Center", "Harbor District", "Tech Park"]

# Real US cities with their states and approximate zip code ranges
CITIES_BY_STATE = {
    "California": [
        ("Los Angeles", "90001"),
        ("San Francisco", "94102"),
        ("San Diego", "92101"),
        ("San Jose", "95101"),
        ("Sacramento", "95814"),
    ],
    "Texas": [
        ("Houston", "77001"),
        ("Dallas", "75201"),
        ("Austin", "78701"),
        ("San Antonio", "78201"),
        ("Fort Worth", "76101"),
    ],
    "New York": [
        ("New York City", "10001"),
        ("Buffalo", "14201"),
        ("Rochester", "14601"),
        ("Albany", "12201"),
        ("Syracuse", "13201"),
    ],
    "Florida": [
        ("Miami", "33101"),
        ("Orlando", "32801"),
        ("Tampa", "33601"),
        ("Jacksonville", "32099"),
        ("Fort Lauderdale", "33301"),
    ],
    "Illinois": [
        ("Chicago", "60601"),
        ("Aurora", "60502"),
        ("Naperville", "60540"),
        ("Springfield", "62701"),
        ("Peoria", "61601"),
    ],
    "Washington": [
        ("Seattle", "98101"),
        ("Tacoma", "98401"),
        ("Spokane", "99201"),
        ("Bellevue", "98004"),
        ("Vancouver", "98660"),
    ],
    "Massachusetts": [
        ("Boston", "02101"),
        ("Cambridge", "02138"),
        ("Worcester", "01601"),
        ("Springfield", "01101"),
        ("Lowell", "01850"),
    ],
    "Colorado": [
        ("Denver", "80201"),
        ("Colorado Springs", "80901"),
        ("Boulder", "80301"),
        ("Aurora", "80010"),
        ("Fort Collins", "80521"),
    ],
}

STATES = list(CITIES_BY_STATE.keys())
PAYMENT_METHODS = ["Credit Card", "Debit Card", "Cash", "Digital Wallet"]
MARITAL_STATUSES = ["Single", "Married", "Divorced", "Widowed"]
OCCUPATIONS = ["Engineer", "Teacher", "Doctor", "Self-Employed", "Unemployed", "Student", "Manager", "Artist", "Sales", "Other"]
PRODUCT_BRANDS = ["Brand X", "Brand Y", "Brand Z", "Brand W", "Brand V"]
PRODUCT_NAMES = ["Product A", "Product B", "Product C", "Product D", "Product E"]
PROMOTION_TYPES = ["20% Off", "Buy One Get One Free", "Flash Sale", "Clearance", "Seasonal Sale", "None"]
PROMOTION_CHANNELS = ["Online", "In-store", "Social Media", "Email"]
SEASONS = ["Winter", "Spring", "Summer", "Fall"]


def get_random_city_state():
    """Get a random city with its state and zip code."""
    state = np.random.choice(STATES)
    city, base_zip = random.choice(CITIES_BY_STATE[state])
    # Add some variation to zip code (keep as string with leading zeros)
    base_zip_int = int(base_zip)
    zip_code = str(base_zip_int + np.random.randint(0, 99)).zfill(5)
    return city, state, zip_code


def generate_customer(customer_id: int, archetype_name: str, archetype: dict) -> list[dict]:
    """Generate a customer with their transactions based on archetype."""
    
    # Customer demographics
    age = np.random.randint(*archetype["age_range"])
    gender = np.random.choice(
        list(archetype["gender_weights"].keys()),
        p=list(archetype["gender_weights"].values())
    )
    income_bracket = np.random.choice(
        archetype["income_bracket"],
        p=archetype["income_weights"]
    )
    loyalty_program = "Yes" if np.random.random() < archetype["loyalty_program"] else "No"
    membership_years_start = np.random.randint(*archetype["membership_years_range"])
    # Churn will be calculated later based on features
    churned = None  # Placeholder - calculated after we have all features
    marital_status = np.random.choice(MARITAL_STATUSES)
    number_of_children = np.random.randint(0, 4)
    education_level = np.random.choice(archetype["education"], p=archetype["education_weights"])
    occupation = np.random.choice(OCCUPATIONS)
    
    # Geographic info - use archetype-based state selection
    customer_state = np.random.choice(archetype["states"], p=archetype["state_weights"])
    customer_city, base_zip = random.choice(CITIES_BY_STATE[customer_state])
    customer_zip_code = str(int(base_zip) + np.random.randint(0, 99)).zfill(5)
    
    preferred_store = np.random.choice(STORE_LOCATIONS)
    store_city, store_state, store_zip_code = get_random_city_state()
    distance_to_store = round(np.random.uniform(1, 50), 2)
    
    # Customer behavior metrics (consistent per customer)
    avg_purchase_value = round(np.random.uniform(*archetype["avg_purchase_value_range"]), 2)
    purchase_frequency = np.random.choice(archetype["purchase_frequency"], p=archetype["frequency_weights"])
    avg_discount_used = round(np.random.uniform(*archetype["avg_discount_used_range"]), 2)
    
    # Digital engagement
    app_usage = np.random.choice(archetype["app_usage"], p=archetype["app_usage_weights"])
    website_visits = np.random.randint(5, 100)
    social_media_engagement = np.random.choice(
        archetype["social_media_engagement"],
        p=archetype["social_weights"]
    )
    email_subscriptions = "Yes" if np.random.random() < 0.6 else "No"
    customer_support_calls = np.random.randint(*archetype["support_calls_range"])
    
    # Generate transactions
    num_transactions = np.random.randint(MIN_TRANSACTIONS, MAX_TRANSACTIONS + 1)
    
    # Determine online vs in-store split
    online_count = int(num_transactions * archetype["online_ratio"])
    in_store_count = num_transactions - online_count
    
    # Transaction date range (last 2 years)
    end_date = datetime(2025, 12, 31)
    start_date = end_date - timedelta(days=730)
    
    transactions = []
    total_sales = 0
    total_items = 0
    total_discounts = 0
    all_purchase_values = []
    
    # Get temporal patterns for this archetype
    temporal_patterns = archetype.get("temporal_patterns", {})
    # Monthly multipliers (12 values for each month of year)
    quantity_monthly_mult = temporal_patterns.get("quantity_monthly_multiplier", [1.0] * 12)
    discount_monthly_boost = temporal_patterns.get("discount_monthly_boost", [0.0] * 12)
    unit_price_monthly_mult = temporal_patterns.get("unit_price_monthly_multiplier", [1.0] * 12)
    # Day of week preferences
    day_weights = temporal_patterns.get("day_weights", [1/7] * 7)
    # Store and payment weights
    store_location_weights = temporal_patterns.get("store_location_weights", {loc: 0.2 for loc in STORE_LOCATIONS})
    payment_weights = temporal_patterns.get("payment_weights", {p: 0.25 for p in PAYMENT_METHODS})
    # Hour weights
    hour_weights = temporal_patterns.get("hour_weights", {h: 1/14 for h in range(8, 22)})
    
    for t_idx in range(num_transactions):
        transaction_id = customer_id * 1000 + t_idx
        
        # Random transaction date, biased toward preferred days
        days_offset = np.random.randint(0, 730)
        transaction_date = start_date + timedelta(days=days_offset)
        
        # Bias toward preferred days of week using weights
        if sum(day_weights) > 0:
            # Normalize weights
            day_w = [w / sum(day_weights) for w in day_weights]
            # Re-sample day if needed based on day preference
            max_attempts = 20
            for attempt in range(max_attempts):
                # Accept based on day weight (higher weight = more likely to keep)
                day_of_week = transaction_date.weekday()
                accept_prob = day_w[day_of_week] * 7  # Normalize so avg day has prob 1
                if np.random.random() < min(accept_prob, 1.0):
                    break
                days_offset = np.random.randint(0, 730)
                transaction_date = start_date + timedelta(days=days_offset)
        
        # Use hour weights from temporal pattern
        hours = list(hour_weights.keys())
        hour_probs = list(hour_weights.values())
        if sum(hour_probs) > 0:
            hour_probs = [p / sum(hour_probs) for p in hour_probs]
            transaction_hour = np.random.choice(hours, p=hour_probs)
        else:
            transaction_hour = np.random.randint(8, 22)
        
        # Get month of year for seasonal patterns (0-11)
        month_of_year = transaction_date.month - 1  # 0-indexed
        
        # Get time-based category weights
        base_categories = archetype["product_categories"]
        base_category_weights = archetype["category_weights"]
        product_category = np.random.choice(base_categories, p=base_category_weights)
        
        product_id = np.random.randint(1000, 9999)
        product_name = np.random.choice(PRODUCT_NAMES)
        product_brand = np.random.choice(PRODUCT_BRANDS)
        product_rating = round(np.random.uniform(1.0, 5.0), 1)
        product_review_count = np.random.randint(10, 1000)
        product_stock = np.random.randint(0, 100)
        product_return_rate = round(np.random.uniform(0.01, 0.3), 2)
        product_size = np.random.choice(["Small", "Medium", "Large", "XL"])
        product_weight = round(np.random.uniform(0.1, 20), 2)
        product_color = np.random.choice(["Red", "Blue", "Green", "Black", "White", "Gray"])
        product_material = np.random.choice(["Plastic", "Metal", "Fabric", "Wood", "Glass"])
        product_manufacture_date = (transaction_date - timedelta(days=np.random.randint(30, 365))).strftime("%Y-%m-%d %H:%M:%S")
        product_expiry_date = (transaction_date + timedelta(days=np.random.randint(180, 730))).strftime("%Y-%m-%d %H:%M:%S")
        product_shelf_life = np.random.randint(90, 365)
        
        # Transaction details - apply quantity monthly multiplier
        base_quantity = np.random.randint(*archetype["quantity_range"])
        quantity_multiplier = quantity_monthly_mult[month_of_year]
        quantity = max(1, int(round(base_quantity * quantity_multiplier)))
        
        # Apply unit price monthly multiplier  
        base_unit_price = np.random.uniform(*archetype["unit_price_range"])
        price_multiplier = unit_price_monthly_mult[month_of_year]
        unit_price = round(base_unit_price * price_multiplier, 2)
        
        # Apply discount monthly boost
        base_discount = np.random.uniform(0, avg_discount_used + 0.05)
        discount_boost = discount_monthly_boost[month_of_year]
        discount_applied = round(min(base_discount + discount_boost, 0.5), 2)  # Cap at 50%
        
        # Apply payment weights
        pay_methods = list(payment_weights.keys())
        pay_probs = list(payment_weights.values())
        if sum(pay_probs) > 0:
            pay_probs = [p / sum(pay_probs) for p in pay_probs]
            payment_method = np.random.choice(pay_methods, p=pay_probs)
        else:
            payment_method = np.random.choice(PAYMENT_METHODS)
        
        # Apply store location weights
        store_locs = list(store_location_weights.keys())
        store_probs = list(store_location_weights.values())
        if sum(store_probs) > 0:
            store_probs = [p / sum(store_probs) for p in store_probs]
            store_location = np.random.choice(store_locs, p=store_probs)
        else:
            store_location = preferred_store if np.random.random() < 0.7 else np.random.choice(STORE_LOCATIONS)
        
        # Calculate transaction value
        transaction_value = round(quantity * unit_price * (1 - discount_applied), 2)
        total_sales += transaction_value
        total_items += quantity
        total_discounts += round(quantity * unit_price * discount_applied, 2)
        all_purchase_values.append(transaction_value)
        
        # Temporal data
        season = SEASONS[(transaction_date.month - 1) // 3]
        weekend = "Yes" if transaction_date.weekday() >= 5 else "No"
        holiday_season = "Yes" if transaction_date.month in [11, 12] else "No"
        
        # Promotion data
        has_promotion = np.random.random() < 0.4
        promotion_id = np.random.randint(100, 999) if has_promotion else None
        promotion_type = np.random.choice(PROMOTION_TYPES[:-1]) if has_promotion else "None"
        promotion_effectiveness = np.random.choice(["High", "Medium", "Low"]) if has_promotion else None
        promotion_channel = np.random.choice(PROMOTION_CHANNELS) if has_promotion else None
        promotion_target_audience = np.random.choice(["New Customers", "Returning Customers", "All"]) if has_promotion else None
        promotion_start = (transaction_date - timedelta(days=np.random.randint(1, 14))).strftime("%Y-%m-%d %H:%M:%S") if has_promotion else None
        promotion_end = (transaction_date + timedelta(days=np.random.randint(1, 30))).strftime("%Y-%m-%d %H:%M:%S") if has_promotion else None

        membership_years = membership_years_start + (transaction_date.year - start_date.year)
        
        transactions.append({
            "customer_id": customer_id,
            "age": age,
            "gender": gender,
            "income_bracket": income_bracket,
            "loyalty_program": loyalty_program,
            "membership_years": membership_years,
            "churned": churned,
            "marital_status": marital_status,
            "number_of_children": number_of_children,
            "education_level": education_level,
            "occupation": occupation,
            "transaction_id": transaction_id,
            "transaction_date": transaction_date.strftime("%Y-%m-%d %H:%M:%S"),
            "product_id": product_id,
            "product_category": product_category,
            "quantity": quantity,
            "unit_price": unit_price,
            "discount_applied": discount_applied,
            "payment_method": payment_method,
            "store_location": store_location,
            "transaction_hour": transaction_hour,
            "day_of_week": transaction_date.strftime("%A"),
            "week_of_year": transaction_date.isocalendar()[1],
            "month_of_year": transaction_date.month,
            "avg_purchase_value": avg_purchase_value,
            "purchase_frequency": purchase_frequency,
            "last_purchase_date": None,  # Will be filled later
            "avg_discount_used": avg_discount_used,
            "preferred_store": preferred_store,
            "online_purchases": online_count,
            "in_store_purchases": in_store_count,
            "avg_items_per_transaction": None,  # Will be filled later
            "avg_transaction_value": None,  # Will be filled later
            "total_returned_items": np.random.randint(0, max(1, quantity // 2)),
            "total_returned_value": None,  # Will be filled later
            "total_sales": None,  # Will be filled later
            "total_transactions": num_transactions,
            "total_items_purchased": None,  # Will be filled later
            "total_discounts_received": None,  # Will be filled later
            "avg_spent_per_category": None,  # Will be filled later
            "max_single_purchase_value": None,  # Will be filled later
            "min_single_purchase_value": None,  # Will be filled later
            "product_name": product_name,
            "product_brand": product_brand,
            "product_rating": product_rating,
            "product_review_count": product_review_count,
            "product_stock": product_stock,
            "product_return_rate": product_return_rate,
            "product_size": product_size,
            "product_weight": product_weight,
            "product_color": product_color,
            "product_material": product_material,
            "product_manufacture_date": product_manufacture_date,
            "product_expiry_date": product_expiry_date,
            "product_shelf_life": product_shelf_life,
            "promotion_id": promotion_id,
            "promotion_type": promotion_type,
            "promotion_start_date": promotion_start,
            "promotion_end_date": promotion_end,
            "promotion_effectiveness": promotion_effectiveness,
            "promotion_channel": promotion_channel,
            "promotion_target_audience": promotion_target_audience,
            "customer_zip_code": customer_zip_code,
            "customer_city": customer_city,
            "customer_state": customer_state,
            "store_zip_code": store_zip_code,
            "store_city": store_city,
            "store_state": store_state,
            "distance_to_store": distance_to_store,
            "holiday_season": holiday_season,
            "season": season,
            "weekend": weekend,
            "customer_support_calls": customer_support_calls,
            "email_subscriptions": email_subscriptions,
            "app_usage": app_usage,
            "website_visits": website_visits,
            "social_media_engagement": social_media_engagement,
            "days_since_last_purchase": None,  # Will be filled later
            "archetype": archetype_name,  # Hidden label for validation
        })
    
    # Sort transactions by date to find transaction deltas
    transactions.sort(key=lambda x: x["transaction_date"])
    last_purchase_date = transactions[-1]["transaction_date"]
    
    # Parse transaction dates and calculate days since last purchase
    parsed_dates = [datetime.strptime(t["transaction_date"], "%Y-%m-%d %H:%M:%S") for t in transactions]
    
    # Calculate deltas between consecutive transactions
    days_since_last_list = []
    for i in range(len(parsed_dates)):
        if i == 0:
            # First transaction - will be filled with average later
            days_since_last_list.append(None)
        else:
            delta = (parsed_dates[i] - parsed_dates[i-1]).days
            days_since_last_list.append(delta)
    
    # Fill first transaction with average of the other deltas
    if len(days_since_last_list) > 1:
        avg_delta = sum(d for d in days_since_last_list[1:]) / len(days_since_last_list[1:])
        days_since_last_list[0] = int(round(avg_delta))
    else:
        days_since_last_list[0] = 0

    # Calculate aggregate metrics
    avg_items_per_trans = round(total_items / num_transactions, 2)
    avg_trans_value = round(total_sales / num_transactions, 2)
    max_purchase = max(all_purchase_values)
    min_purchase = min(all_purchase_values)
    avg_spent_category = round(total_sales / len(archetype["product_categories"]), 2)
    total_returned_value = round(total_sales * np.random.uniform(0.01, 0.1), 2)
    
    # Calculate average purchase interval
    if len(transactions) > 1:
        dates = sorted([datetime.strptime(t["transaction_date"], "%Y-%m-%d %H:%M:%S") for t in transactions])
        intervals = [(dates[i+1] - dates[i]).days for i in range(len(dates)-1)]
        avg_purchase_interval = round(sum(intervals) / len(intervals), 2)
    else:
        avg_purchase_interval = 0
    
    # Calculate derived features
    loyalty_score = round(
        (membership_years / 15) * 0.3 + 
        (avg_purchase_value / 500) * 0.3 + 
        (1 if loyalty_program == "Yes" else 0) * 0.4,
        2
    ) * 100
    
    # Use avg_purchase_interval for churn risk score (scalar value)
    churn_risk_score = round(
        (avg_purchase_interval / 365) * 0.4 +
        (1 - total_sales / 10000) * 0.3 +
        (customer_support_calls / 10) * 0.3,
        2
    ) * 100
    churn_risk_score = max(0, min(100, churn_risk_score))
    
    customer_lifetime_value = round(total_sales * (1 + membership_years * 0.1), 2)
    
    # Calculate churn probability based on multiple features with STRONGER relationships
    # This creates more realistic, predictable churn patterns
    # Higher base rates ensure survival curve approaches 0% over time
    
    # === PRIMARY CHURN DRIVERS (high impact) ===
    
    # 1. Loyalty program is the strongest protector against churn
    # Members have 30-40% base churn, non-members have 60-75% base churn
    if loyalty_program == "Yes":
        base_churn = 0.35
    else:
        base_churn = 0.65
    
    # 2. Customer support calls - strong positive indicator of churn
    # 0 calls = no impact, 3+ calls = major churn risk
    if customer_support_calls == 0:
        support_modifier = -0.08  # Reduces churn
    elif customer_support_calls <= 2:
        support_modifier = 0.05
    elif customer_support_calls <= 4:
        support_modifier = 0.12
    else:
        support_modifier = 0.20  # High support = high churn risk
    
    # 3. Purchase frequency - infrequent buyers churn more
    freq_modifier_map = {
        "Daily": -0.12,    # Very engaged, low churn
        "Weekly": -0.06,   # Engaged, lower churn
        "Monthly": 0.05,   # Moderate engagement
        "Yearly": 0.15,    # Low engagement, high churn
    }
    frequency_modifier = freq_modifier_map.get(purchase_frequency, 0.0)
    
    # 4. Average purchase value - high spenders are less likely to churn
    if avg_purchase_value >= 200:
        value_modifier = -0.12
    elif avg_purchase_value >= 100:
        value_modifier = -0.05
    elif avg_purchase_value >= 50:
        value_modifier = 0.0
    else:
        value_modifier = 0.10  # Low spenders churn more
    
    # 5. Membership years - tenure affects churn in a U-shaped curve
    # New customers churn more, mid-tenure are stable, very long tenure eventually churn
    if membership_years >= 20:
        tenure_modifier = 0.25  # Very long tenure - life changes, moving, etc.
    elif membership_years >= 15:
        tenure_modifier = 0.15  # Starting to consider alternatives
    elif membership_years >= 10:
        tenure_modifier = 0.05  # Some fatigue
    elif membership_years >= 5:
        tenure_modifier = -0.08  # Stable, loyal period
    elif membership_years >= 2:
        tenure_modifier = -0.03
    else:
        tenure_modifier = 0.10  # New customers churn more
    
    # === SECONDARY FACTORS (smaller impact) ===
    
    # Total sales impact
    if total_sales >= 2000:
        sales_modifier = -0.05
    elif total_sales <= 500:
        sales_modifier = 0.05
    else:
        sales_modifier = 0.0
    
    # Combine all factors
    churn_probability = (
        base_churn +
        support_modifier +
        frequency_modifier +
        value_modifier +
        tenure_modifier +
        sales_modifier
    )
    
    # Add small random noise (±5%) to prevent perfect prediction
    noise = np.random.uniform(-0.05, 0.05)
    churn_probability += noise
    
    # Clamp probability to valid range
    churn_probability = max(0.05, min(0.90, churn_probability))
    
    # Determine churn outcome
    did_churn = np.random.random() < churn_probability
    
    # Update all transactions with aggregate values
    # Churn is an EVENT - only the last transaction can show churn="Yes"
    # All prior transactions show "No" (customer was still active)
    for i, t in enumerate(transactions):
        # Only the last transaction reflects the final churn status
        if i == len(transactions) - 1:
            t["churned"] = "Yes" if did_churn else "No"
        else:
            t["churned"] = "No"  # Customer was active at this point
        t["last_purchase_date"] = last_purchase_date
        t["avg_items_per_transaction"] = avg_items_per_trans
        t["avg_transaction_value"] = avg_trans_value
        t["total_sales"] = round(total_sales, 2)
        t["total_items_purchased"] = total_items
        t["total_discounts_received"] = round(total_discounts, 2)
        t["avg_spent_per_category"] = avg_spent_category
        t["max_single_purchase_value"] = round(max_purchase, 2)
        t["min_single_purchase_value"] = round(min_purchase, 2)
        t["total_returned_value"] = total_returned_value
        t["days_since_last_purchase"] = days_since_last_list[i]
        t["avg_purchase_interval"] = avg_purchase_interval
        t["customer_lifetime_value"] = customer_lifetime_value
        t["loyalty_score"] = loyalty_score
        t["churn_risk_score"] = churn_risk_score
    
    return transactions


def generate_dataset() -> pd.DataFrame:
    """Generate the complete synthetic dataset."""
    
    # Assign customers to archetypes based on weights
    archetype_names = list(ARCHETYPES.keys())
    archetype_weights = [ARCHETYPES[name]["weight"] for name in archetype_names]
    
    all_transactions = []
    
    for customer_id in range(1, NUM_CUSTOMERS + 1):
        # Select archetype for this customer
        archetype_name = np.random.choice(archetype_names, p=archetype_weights)
        archetype = ARCHETYPES[archetype_name]
        
        # Generate customer transactions
        customer_transactions = generate_customer(customer_id, archetype_name, archetype)
        all_transactions.extend(customer_transactions)
        
        if customer_id % 100 == 0:
            print(f"Generated {customer_id} customers...")
    
    df = pd.DataFrame(all_transactions)
    
    # Reorder columns to match original format
    column_order = [
        "customer_id", "age", "gender", "income_bracket", "loyalty_program",
        "membership_years", "churned", "marital_status", "number_of_children",
        "education_level", "occupation", "transaction_id", "transaction_date",
        "product_id", "product_category", "quantity", "unit_price", "discount_applied",
        "payment_method", "store_location", "transaction_hour", "day_of_week",
        "week_of_year", "month_of_year", "avg_purchase_value", "purchase_frequency",
        "last_purchase_date", "avg_discount_used", "preferred_store", "online_purchases",
        "in_store_purchases", "avg_items_per_transaction", "avg_transaction_value",
        "total_returned_items", "total_returned_value", "total_sales", "total_transactions",
        "total_items_purchased", "total_discounts_received", "avg_spent_per_category",
        "max_single_purchase_value", "min_single_purchase_value", "product_name",
        "product_brand", "product_rating", "product_review_count", "product_stock",
        "product_return_rate", "product_size", "product_weight", "product_color",
        "product_material", "product_manufacture_date", "product_expiry_date",
        "product_shelf_life", "promotion_id", "promotion_type", "promotion_start_date",
        "promotion_end_date", "promotion_effectiveness", "promotion_channel",
        "promotion_target_audience", "customer_zip_code", "customer_city", "customer_state",
        "store_zip_code", "store_city", "store_state", "distance_to_store",
        "holiday_season", "season", "weekend", "customer_support_calls",
        "email_subscriptions", "app_usage", "website_visits", "social_media_engagement",
        "days_since_last_purchase", "avg_purchase_interval", "customer_lifetime_value",
        "loyalty_score", "churn_risk_score", "archetype"
    ]
    
    df = df[column_order]
    
    return df


if __name__ == "__main__":
    print("Generating synthetic retail dataset...")
    print(f"Creating {NUM_CUSTOMERS} customers with {MIN_TRANSACTIONS}-{MAX_TRANSACTIONS} transactions each")
    print("\nArchetypes:")
    for name, arch in ARCHETYPES.items():
        print(f"  - {name}: {arch['weight']*100:.0f}% of customers")
    print()
    
    df = generate_dataset()
    
    # Save to CSV
    output_path = "data/synthetic_retail_data.csv"
    df.to_csv(output_path, index=False)
    
    print(f"\nDataset saved to {output_path}")
    print(f"Total rows: {len(df):,}")
    print(f"Unique customers: {df['customer_id'].nunique():,}")
    print(f"Transactions per customer: {len(df) / df['customer_id'].nunique():.1f} avg")
    
    # Print archetype distribution
    print("\nArchetype distribution:")
    archetype_counts = df.drop_duplicates("customer_id")["archetype"].value_counts()
    for arch, count in archetype_counts.items():
        print(f"  {arch}: {count} customers ({count/NUM_CUSTOMERS*100:.1f}%)")
    
    print("\nSample statistics by archetype:")
    summary = df.groupby("archetype").agg({
        "age": "mean",
        "avg_purchase_value": "mean",
        "total_sales": "mean",
        "churn_risk_score": "mean",
        "loyalty_score": "mean",
    }).round(2)
    print(summary)
