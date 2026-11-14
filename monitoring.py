from evidently import Dataset, DataDefinition
from evidently.core.datasets import Regression
from evidently import Report
from evidently.presets import DataDriftPreset
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load the original dataset
df = pd.read_csv("data/ecommerce_sales_analytics_5000.csv")

# 2. Select the eight model features
features = [
    "product_category",
    "region",
    "quantity",
    "unit_price",
    "discount",
    "payment_method",
    "delivery_days",
    "customer_rating"
]

X = df[features]
y = df["revenue"]

# 3. Recreate the original training/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# 4. Define reference and current datasets
reference_data = X_train.copy()
current_data = X_test.copy()

# 5. Check the datasets
print("Reference data:", reference_data.shape)
print("Current data:", current_data.shape)

print("\nReference sample:")
print(reference_data.head())

# 6. Create a data drift report
report = Report([
    DataDriftPreset()
])

# 7. Run the comparison
result = report.run(
    reference_data=reference_data,
    current_data=current_data
)

# 8. Save the report
result.save_html("data_drift_report.html")

print("\nData drift report generated successfully!")

# 9. Simulate a change in incoming data
drifted_data = current_data.copy()

drifted_data["unit_price"] = (
    drifted_data["unit_price"] * 3
)

# 10. Generate another drift report
drift_report = Report([
    DataDriftPreset()
])

drift_result = drift_report.run(
    reference_data=reference_data,
    current_data=drifted_data
)

drift_result.save_html(
    "simulated_drift_report.html"
)

print("\nSimulated drift report generated!")

# 11. Model performance monitoring

import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load the saved model
model = joblib.load("models/tuned_random_forest.joblib")

# Generate predictions
predictions = model.predict(X_test)

# Calculate performance metrics
mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

# Display results
print("\nMODEL PERFORMANCE RESULTS")
print("-------------------------")
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2:", round(r2, 4))

from evidently import Report
from evidently.presets import RegressionPreset

# Prepare performance monitoring data
performance_data = pd.DataFrame({
    "revenue": y_test.values,
    "prediction": predictions
})

# Define the regression task
data_definition = DataDefinition(
    regression=[
        Regression(
            target="revenue",
            prediction="prediction"
        )
    ]
)

# Convert pandas DataFrame into Evidently Dataset
performance_dataset = Dataset.from_pandas(
    performance_data,
    data_definition=data_definition
)

# Generate performance report
performance_report = Report([
    RegressionPreset()
])

performance_result = performance_report.run(
    current_data=performance_dataset
)

# Save report
performance_result.save_html("model_performance_report.html")

print("\nModel performance report generated successfully!")