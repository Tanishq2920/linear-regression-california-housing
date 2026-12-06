import os
import joblib
import numpy as np

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Create models directory if it does not exist
os.makedirs("models", exist_ok=True)

# Load California Housing dataset
housing = fetch_california_housing(as_frame=True)
df = housing.frame

# Separate input features and target variable
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

# Divide dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create pipeline: scaling followed by Linear Regression
model = Pipeline([
    ("scaler", StandardScaler()),
    ("regressor", LinearRegression())
])

# Train the model
print("Training Linear Regression...")
model.fit(X_train, y_train)

# Generate predictions
predictions = model.predict(X_test)

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, predictions)

# Display results
print("\nMODEL PERFORMANCE")
print("-------------------------")
print("MAE:", round(mae, 4))
print("MSE:", round(mse, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))

# Save trained model
joblib.dump(model, "models/linear_regression.pkl")

print("\nModel saved successfully!")
