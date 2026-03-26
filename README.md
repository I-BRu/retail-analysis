# Retail Analysis Streamlit Web App

This repo contains a demo Streamlit app for retail data analysis, data exploration and predictive analytics.

Features of the application include:
- Descriptive statistics over entire dataset and quick customer snapshots
- Chloropleths, bar charts and box plots exploring customer behavior
- Churn analysis (survival analysis and random forest classifier for feature importances)
- Timeline (transaction history / time series) clustering, eval, and feature importances

## Data

This repo uses generated/synthetic data which consists of retail transactions for 1000 customers with fields in categories such as general customer information, transactional data, product details, promotional information, and customer behavior metrics.  See [DATA_DICTIONARY.md](./DATA_DICTIONARY.md) for comprehensive data field definitions.

## Run the App Locally

This project uses [uv](https://docs.astral.sh/uv/) for package management.

### Install uv (if not already installed)

```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or with Homebrew
brew install uv
```

### Install the package

```bash
# Clone the repository
git clone https://github.com/michhar/retail-analysis-streamlit-app.git
cd retail-analysis-streamlit-app

# Create virtual environment and install dependencies
uv sync

# Or install in development mode
uv pip install -e .
```

### Run the Streamlit App

```bash
uv run streamlit run app.py
```

## Run the App with Docker

You can also run the app in a Docker container.

### Build the Docker Image

```bash
docker build -t retail-analysis .
```

### Run the Container

#### macOS / Linux

```bash
docker run -p 8501:8501 retail-analysis
```

#### Windows (Command Prompt)

```cmd
docker run -p 8501:8501 retail-analysis
```

#### Windows (PowerShell)

```powershell
docker run -p 8501:8501 retail-analysis
```

Once running, open your browser and navigate to [http://localhost:8501](http://localhost:8501) to view the app.

### Stop the Container

To stop the running container, press `Ctrl+C` in the terminal, or find and stop it with:

```bash
docker ps
docker stop <container_id>
```

## Exploratory Data Analysis

Thoughtful exploratory data analysis can reveal patterns that will help inform the type of downstream analysis that should be done and provide immedidiate value through data visualizations (dashboards like here).  See below for potential questions that can be asked of this retail dataset.

### Potential Questions of the Data

#### Customer Behavior & Segmentation

1. How does `avg_purchase_value` vary across `income_bracket` and `age` groups? This could be explored with box plots.
2. What is the relationship between `membership_years` and `customer_lifetime_value`? This could be explored with Pearson correlation.
3. Which `purchase_frequency` patterns are most common, and how do they correlate with `total_sales`? This could be explored with box plots.
4. How do `online_purchases` vs `in_store_purchases` differ by `age`, `gender`, or `customer_city`? This could be explored with stacked bar charts.

#### Churn & Retention Analysis

5. What features (`days_since_last_purchase`, `customer_support_calls`, `avg_discount_used`) are most predictive of `churned` customers? Here we could build a classifier and look at the feature importances (contributions of each variable to the model prediciton - e.g., `sklearn.ensemble.RandomForestClassifier` by default uses Mean Decrease in Impurity to calculate feature importances, see https://scikit-learn.org/stable/auto_examples/ensemble/plot_forest_importances.html)
6. How does `loyalty_program` membership affect `churn_risk_score` and `total_sales`? Here we could either buld a classifier and look at feature importances or perform a two-sided t-test for `churn_risk_score`'s separated by loyalty_program (and same for `total_sales`).
7. Is there a threshold of `days_since_last_purchase` that signals high churn risk?  Here we need to define what "high churn risk" is.  You could explore the data using simple Pearson correlation. You'd want to see if it's predictive, you could build a good model, so perhaps build a logistic regression classifier with segmented churn risk scores as the outcome variable.  You could also do some time series analysis, since this is time series data (multiple transactions per person), such as change point detection or anomaly detection and see if those points tend to correlate with higher `churn_risk_score`s.

#### Store Health & Performance

8. Which `store_location` has the highest `total_sales` and lowest `total_returned_value`?
9. How does `distance_to_store` impact `purchase_frequency` and `preferred_store` selection?
10. What is the `product_return_rate` by `product_category` and `store_location`?

#### Product & Category Insights

11. Which `product_category` drives the highest `total_sales` and has the best `product_rating`?
12. How does `product_rating` correlate with `product_review_count` and sales volume?
13. What is the relationship between `unit_price`, `discount_applied`, and `quantity` purchased?

#### Promotional Effectiveness

14. Which `promotion_type` has the highest `promotion_effectiveness` and drives the most `total_transactions`?
15. How does `promotion_channel` (Online, In-store, Social Media) perform across different `promotion_target_audience` segments?
16. Do promotions increase `total_items_purchased` or just shift timing of purchases?

#### Temporal & Seasonal Trends

17. How do `total_sales` vary by `season`, `holiday_season`, and `weekend`?
18. What is the `avg_purchase_interval` trend over time—are customers purchasing more or less frequently?

#### Customer Engagement

19. Does `app_usage` or `website_visits` correlate with higher `total_sales` or lower `churn_risk_score`?
20. How does `email_subscriptions` status affect `avg_discount_used` and response to promotions?
21. Is `social_media_engagement` linked to `loyalty_score` or `customer_lifetime_value`?

## Evaluation Metrics

### Churn Analysis

For the Kaplan-Meier curves (survival analysis), the following evaluation metrics and techniques are helpful in understanding the quality of the model:
1. Median survival time: time at which 50% of subjects have experienced the event
2. 95% confidence intervals: uncertainty bounds around the survival curve (95% probability that the mean is in this range)
3. Censoring added to visualization: these are the tick marks showing censored observations
4. Concordance Index (c-index): measures discriminative ability (how well the model ranks patients by risk) with the range between 0.0-1.0 (higher is better) as calculated by the `lifelines` library ([ref](https://lifelines.readthedocs.io/en/latest/lifelines.utils.html#lifelines.utils.concordance_index)).
5. Log-rank test p-value: statistical test for differences between survival curves (e.g., by category).

For the Random Forest classifier, the following evaluation metrics are helpful:
1. Accuracy: overall correct predictions / total predictions
2. Precision: true positives / (true positives + false positives). This gives us a feel for the ratio of "false alarms" (or prevalence of false positives) way may get from this model.
3. Recall (Sensitivity): true positives / (true positives + false negatives). This gives us a feel for what we may be missing as a true positive (with the prevalence of false negatives).
3. F1 Score: harmonic mean of precision and recall.
4. Confusion matrix: 2x2 matrix showing TP, TN, FP, FN for the model as a quick visual way to see for each class how performant this model is (where for us the classes are churn / no churn).

### Timeline Clustering

We could use the following for timeline clustering:

1. Silhouette score: measures how similar each data point is to its own cluster compared to other clusters (ranging from -1 to 1, where higher is better).
2. Normalized Mutual Information (NMI): measures how well the discovered clusters align with known ground truth labels (ranging from 0 to 1, where 1 indicates perfect agreement).

## Deploying to Azure

You can deploy this app to Azure using Azure Container Registry (ACR) as an Azure Web App. The following instructions use the Azure CLI (tested with version 2.82.0).

### Prerequisites

- [Azure CLI](https://docs.microsoft.com/en-us/cli/azure/install-azure-cli) installed
- An active Azure subscription
- Docker installed locally

### 1. Log in to Azure

```bash
az login
```

### 2. Create a Resource Group

```bash
az group create --name <your-resource-group> --location <your-location>
```

> For help, you can always use the full `az` command without args followed by `--help`, e.g., `az webapp config container set --help`

Replace `<your-resource-group>` with your desired resource group name (e.g., `retail-app-rg`) and `<your-location>` with an Azure region (e.g., `eastus`, `westus2`).

### 3. Create an Azure Container Registry

```bash
az acr create --resource-group <your-resource-group> --name <your-acr-name> --sku Basic --admin-enabled true
```

Replace `<your-acr-name>` with a globally unique registry name (e.g., `retailanalysisacr`).

### 4. Log in to the Container Registry

```bash
az acr login --name <your-acr-name> --resource-group <your-resource-group>
```

### 5. Build and Push the Docker Image

```bash
# Build the image for linux and push to ACR
docker buildx build --platform=linux/amd64 -t mhanalysisacr.azurecr.io/retail-analysis:latest --push .
```

### 6. Get ACR Credentials

```bash
az acr credential show --name <your-acr-name> --resource-group <your-resource-group>
```

Note the `username` and `password` from the output.

### 7. Create an Azure Web App

```bash
az appservice plan create --name <your-app-plan> --resource-group <your-resource-group> --sku B3 --is-linux

az webapp create --resource-group <your-resource-group> --plan <your-app-plan> --name <your-webapp-name> --deployment-container-image-name <your-acr-name>.azurecr.io/retail-analysis:latest
```

Replace `<your-app-plan>` with your App Service plan name (e.g., `retail-app-plan`) and `<your-webapp-name>` with a globally unique web app name (e.g., `retail-analysis-app`).

### 8. Configure the Web App to Use ACR

```bash
az webapp config container set --name <your-webapp-name> --resource-group <your-resource-group> --container-image-name <your-acr-name>.azurecr.io/retail-analysis:latest --container-registry-url https://<your-acr-name>.azurecr.io  --container-registry-user <acr-username> --container-registry-password <acr-password>
```

Replace `<acr-username>` and `<acr-password>` with the credentials from step 6.

### 9. Set the Port

```bash
az webapp config appsettings set --resource-group <your-resource-group> --name <your-webapp-name> --settings WEBSITES_PORT=8501
```

### 10. Access Your App

Your app will be available at:

```
https://<your-webapp-name>.azurewebsites.net
```

## References

1. The inspiration for the data dictionary and generated dataset came from a Kaggle Dataset - [Retail Sales and Customer Behavior Analysis](https://www.kaggle.com/datasets/utkalk/large-retail-data-set-for-eda).