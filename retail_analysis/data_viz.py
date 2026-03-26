"""Data visualization module for retail analysis."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


# Pastel color palette for categorical variables (10 colors)
PASTEL_COLORS = [
    "#FF9999",  # Pastel red/coral
    "#99D6FF",  # Pastel blue
    "#FFB366",  # Pastel orange
    "#99E699",  # Pastel green
    "#FFEB99",  # Pastel yellow
    "#CC99FF",  # Pastel purple
    "#FF99CC",  # Pastel pink
    "#99FFCC",  # Pastel mint
    "#FFD699",  # Pastel peach
    "#C2C2F0",  # Pastel periwinkle
]


# Mapping of zip code prefixes to approximate lat/lon coordinates
# Based on US zip code regions
ZIP_TO_COORDS = {
    # California
    "900": (34.0522, -118.2437),  # Los Angeles
    "941": (37.7749, -122.4194),  # San Francisco
    "921": (32.7157, -117.1611),  # San Diego
    "951": (37.3382, -121.8863),  # San Jose
    "958": (38.5816, -121.4944),  # Sacramento
    # Texas
    "770": (29.7604, -95.3698),   # Houston
    "752": (32.7767, -96.7970),   # Dallas
    "787": (30.2672, -97.7431),   # Austin
    "782": (29.4241, -98.4936),   # San Antonio
    "761": (32.7555, -97.3308),   # Fort Worth
    # New York
    "100": (40.7128, -74.0060),   # New York City
    "142": (42.8864, -78.8784),   # Buffalo
    "146": (43.1566, -77.6088),   # Rochester
    "122": (42.6526, -73.7562),   # Albany
    "132": (43.0481, -76.1474),   # Syracuse
    # Florida
    "331": (25.7617, -80.1918),   # Miami
    "328": (28.5383, -81.3792),   # Orlando
    "336": (27.9506, -82.4572),   # Tampa
    "320": (30.3322, -81.6557),   # Jacksonville
    "333": (26.1224, -80.1373),   # Fort Lauderdale
    # Illinois
    "606": (41.8781, -87.6298),   # Chicago
    "605": (41.7606, -88.3201),   # Aurora/Naperville
    "627": (39.7817, -89.6501),   # Springfield
    "616": (40.6936, -89.5890),   # Peoria
    # Washington
    "981": (47.6062, -122.3321),  # Seattle
    "984": (47.2529, -122.4443),  # Tacoma
    "992": (47.6588, -117.4260),  # Spokane
    "980": (47.6101, -122.2015),  # Bellevue
    "986": (45.6387, -122.6615),  # Vancouver
    # Massachusetts
    "021": (42.3601, -71.0589),   # Boston
    "021": (42.3736, -71.1097),   # Cambridge
    "016": (42.2626, -71.8023),   # Worcester
    "011": (42.1015, -72.5898),   # Springfield MA
    "018": (42.6334, -71.3162),   # Lowell
    # Colorado
    "802": (39.7392, -104.9903),  # Denver
    "809": (38.8339, -104.8214),  # Colorado Springs
    "803": (40.0150, -105.2705),  # Boulder
    "800": (39.7294, -104.8319),  # Aurora CO
    "805": (40.5853, -105.0844),  # Fort Collins
}


def get_coords_from_zip(zip_code: str) -> tuple[float, float]:
    """Get approximate lat/lon from zip code prefix."""
    if pd.isna(zip_code):
        return None, None
    
    zip_str = str(zip_code).zfill(5)
    
    # Try 3-digit prefix first
    prefix_3 = zip_str[:3]
    if prefix_3 in ZIP_TO_COORDS:
        lat, lon = ZIP_TO_COORDS[prefix_3]
        # Add small random offset to prevent overlapping
        import random
        lat += random.uniform(-0.1, 0.1)
        lon += random.uniform(-0.1, 0.1)
        return lat, lon
    
    # Default coordinates (center of US)
    return 39.8283, -98.5795


def create_customer_map(df: pd.DataFrame) -> go.Figure:
    """Create an interactive US map showing customer locations.
    
    Points are:
    - Colored by income bracket (Low=blue, Medium=green, High=purple)
    - Red outline indicates churned customers
    
    Args:
        df: DataFrame with customer data including customer_zip_code, 
            income_bracket, and churned columns.
            
    Returns:
        Plotly figure object.
    """
    # Get unique customers
    df_sorted = df.sort_values('transaction_date', ascending=False)
    customers = df_sorted.drop_duplicates(subset=["customer_id"], keep='first').copy()
    
    # Add coordinates based on zip code
    coords = customers["customer_zip_code"].apply(
        lambda z: pd.Series(get_coords_from_zip(z), index=["lat", "lon"])
    )
    customers = pd.concat([customers, coords], axis=1)
    
    # Filter out rows with missing coordinates
    customers = customers.dropna(subset=["lat", "lon"])
    
    # Map income to color
    income_color_map = {"Low": "#3498DB", "Medium": "#27AE60", "High": "#9B59B6"}
    customers["marker_color"] = customers["income_bracket"].map(income_color_map).fillna("#95A5A6")
    
    # Map churn to outline color (red for churned, transparent for active)
    customers["outline_color"] = customers["churned"].apply(
        lambda x: "#E74C3C" if x == "Yes" else "rgba(0,0,0,0)"
    )
    customers["outline_width"] = customers["churned"].apply(
        lambda x: 2 if x == "Yes" else 0
    )
    
    # Create the figure using graph_objects for more control
    fig = go.Figure()
    
    # Add points for each income bracket to create proper legend
    for income, color in income_color_map.items():
        subset = customers[customers["income_bracket"] == income]
        
        # Separate churned and non-churned for proper display
        non_churned = subset[subset["churned"] == "No"]
        churned = subset[subset["churned"] == "Yes"]
        
        # Add non-churned points
        if len(non_churned) > 0:
            fig.add_trace(go.Scattergeo(
                lat=non_churned["lat"],
                lon=non_churned["lon"],
                mode="markers",
                marker=dict(
                    size=10,
                    color=color,
                    opacity=0.4,
                    line=dict(width=0),
                ),
                name=f"{income} Income",
                legendgroup=income,
                showlegend=True,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Customer ID: %{customdata[1]}<br>"
                    "State: %{customdata[2]}<br>"
                    "Income: %{customdata[3]}<br>"
                    "Churned: No<extra></extra>"
                ),
                customdata=non_churned[["customer_city", "customer_id", "customer_state", "income_bracket"]].values,
            ))
        
        # Add churned points with star symbol
        if len(churned) > 0:
            fig.add_trace(go.Scattergeo(
                lat=churned["lat"],
                lon=churned["lon"],
                mode="markers",
                marker=dict(
                    size=12,
                    color=color,
                    opacity=0.4,
                    symbol="star",
                ),
                name=f"{income} Income (Churned)",
                legendgroup=income,
                showlegend=False,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Customer ID: %{customdata[1]}<br>"
                    "State: %{customdata[2]}<br>"
                    "Income: %{customdata[3]}<br>"
                    "Churned: Yes<extra></extra>"
                ),
                customdata=churned[["customer_city", "customer_id", "customer_state", "income_bracket"]].values,
            ))
    
    # Update layout
    fig.update_layout(
        title="Customer Locations by Income Bracket",
        geo=dict(
            scope="usa",
            showland=True,
            landcolor="rgb(243, 243, 243)",
            countrycolor="rgb(204, 204, 204)",
            showlakes=True,
            lakecolor="rgb(255, 255, 255)",
            subunitcolor="rgb(204, 204, 204)",
            showsubunits=True,
        ),
        legend=dict(
            title="Income Bracket",
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(255, 255, 255, 0.8)",
        ),
        margin=dict(l=0, r=0, t=50, b=0),
        height=500,
    )
    
    return fig


def create_categorical_boxplot(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str,
    x_label: str | None = None,
    y_label: str | None = None,
    category_order: list[str] | None = None,
    height: int = 450,
) -> go.Figure:
    """Create a generic boxplot visualization with pastel colors for each category.
    
    This function automatically:
    - Gets unique customers from the dataframe
    - Extracts unique categories from the x_col
    - Assigns pastel colors to each category
    - Creates a boxplot with proper hover formatting
    
    Args:
        df: DataFrame with the data (will be deduplicated by customer_id).
        x_col: Column name for x-axis (categorical).
        y_col: Column name for y-axis (numeric).
        title: Chart title.
        x_label: X-axis label (defaults to x_col with underscores replaced by spaces).
        y_label: Y-axis label (defaults to y_col with underscores replaced by spaces).
        category_order: Optional list specifying the order of x-axis categories.
            If not provided, categories will be sorted alphabetically.
        height: Chart height in pixels.
        
    Returns:
        Plotly figure object.
    """
    # Get unique customers
    customers = df.drop_duplicates(subset=["customer_id"]).copy()
    
    # Get unique categories from the x column
    if category_order:
        categories = category_order
    else:
        categories = sorted(customers[x_col].dropna().unique())
    
    # Create color mapping using pastel palette
    color_map = {cat: PASTEL_COLORS[i % len(PASTEL_COLORS)] for i, cat in enumerate(categories)}
    
    # Create figure using graph_objects for better hover control
    fig = go.Figure()
    
    for cat in categories:
        cat_data = customers[customers[x_col] == cat][y_col]
        if len(cat_data) > 0:
            fig.add_trace(go.Box(
                y=cat_data,
                name=str(cat),
                marker_color=color_map.get(cat, "#95A5A6"),
                opacity=0.9,
                boxmean=False,
                hoverinfo="y",  # Only show y values (the statistics)
            ))
    
    # Format axis labels
    formatted_x_label = x_label or x_col.replace("_", " ").title()
    formatted_y_label = y_label or y_col.replace("_", " ").title()
    
    fig.update_layout(
        title=title,
        xaxis_title=formatted_x_label,
        yaxis_title=formatted_y_label,
        height=height,
        margin=dict(l=50, r=50, t=50, b=50),
        showlegend=False,
    )
    
    return fig


def create_stacked_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_cols: list[str],
    title: str,
    x_label: str | None = None,
    y_label: str | None = None,
    legend_labels: list[str] | None = None,
    category_order: list[str] | None = None,
    height: int = 450,
) -> go.Figure:
    """Create a stacked bar chart visualization with pastel colors.
    
    This function automatically:
    - Gets unique customers from the dataframe
    - Aggregates the y_cols values by the x_col categories
    - Assigns pastel colors to each y_col series
    - Creates a stacked bar chart
    
    Args:
        df: DataFrame with the data (will be deduplicated by customer_id).
        x_col: Column name for x-axis (categorical grouping).
        y_cols: List of column names to stack (numeric values to sum).
        title: Chart title.
        x_label: X-axis label (defaults to x_col with underscores replaced by spaces).
        y_label: Y-axis label (defaults to "Count").
        legend_labels: Optional list of labels for the legend (must match y_cols length).
        category_order: Optional list specifying the order of x-axis categories.
            If not provided, categories will be sorted alphabetically.
        height: Chart height in pixels.
        
    Returns:
        Plotly figure object.
    """
    # Get unique customers
    customers = df.drop_duplicates(subset=["customer_id"]).copy()
    
    # Get unique categories from the x column
    if category_order:
        categories = category_order
    else:
        categories = sorted(customers[x_col].dropna().unique())
    
    # Aggregate the y columns by the x column
    aggregated = customers.groupby(x_col)[y_cols].sum().reindex(categories)
    
    # Create color mapping using pastel palette
    colors = [PASTEL_COLORS[i % len(PASTEL_COLORS)] for i in range(len(y_cols))]
    
    # Use legend labels if provided, otherwise format column names
    labels = legend_labels if legend_labels else [col.replace("_", " ").title() for col in y_cols]
    
    # Create figure using graph_objects for stacked bar
    fig = go.Figure()
    
    for i, y_col in enumerate(y_cols):
        fig.add_trace(go.Bar(
            x=[str(cat) for cat in categories],
            y=aggregated[y_col].values,
            name=labels[i],
            marker_color=colors[i],
            opacity=0.9,
            hovertemplate=f"{labels[i]}: %{{y:,.0f}}<extra></extra>",
        ))
    
    # Format axis labels
    formatted_x_label = x_label or x_col.replace("_", " ").title()
    formatted_y_label = y_label or "Count"
    
    fig.update_layout(
        title=title,
        xaxis_title=formatted_x_label,
        yaxis_title=formatted_y_label,
        barmode="stack",
        height=height,
        margin=dict(l=50, r=50, t=50, b=50),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
    )
    
    return fig

