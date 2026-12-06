import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ----------------------------------
# PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="California Housing Predictor",
    page_icon="??",
    layout="wide"
)


# ----------------------------------
# LOAD DATASET
# ----------------------------------

@st.cache_data
def load_data():

    housing = fetch_california_housing(as_frame=True)

    return housing.frame


# ----------------------------------
# LOAD TRAINED MODEL
# ----------------------------------

@st.cache_resource
def load_model():

    return joblib.load("models/linear_regression.pkl")


df = load_data()


# Display an understandable error if model has not been trained
try:
    model = load_model()
except FileNotFoundError:
    st.error("Model not found. Run: python -m src.train_model")
    st.stop()


# ----------------------------------
# SIDEBAR NAVIGATION
# ----------------------------------

st.sidebar.title("?? Housing Predictor")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Dataset Analysis",
        "House Price Prediction"
    ]
)


# ----------------------------------
# PREPARE TEST DATA FOR EVALUATION
# ----------------------------------

X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

predictions = model.predict(X_test)


# ----------------------------------
# DASHBOARD OVERVIEW
# ----------------------------------

if page == "Dashboard Overview":

    st.title("California Housing Price Prediction")

    st.write(
        "An interactive Machine Learning application "
        "powered by Linear Regression."
    )

    # Dataset statistics
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", f"{len(df):,}")
    col2.metric("Input Features", len(X.columns))
    col3.metric("Algorithm", "Linear Regression")

    st.divider()

    # Calculate model metrics
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    st.subheader("Model Performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("MAE", f"{mae:.4f}")
    c2.metric("MSE", f"{mse:.4f}")
    c3.metric("RMSE", f"{rmse:.4f}")
    c4.metric("R2 Score", f"{r2:.4f}")

    # Actual vs predicted visualization
    st.subheader("Actual vs Predicted Values")

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.scatter(y_test, predictions, alpha=0.3)

    ax.set_xlabel("Actual House Value")
    ax.set_ylabel("Predicted House Value")
    ax.set_title("Actual vs Predicted")

    st.pyplot(fig)


# ----------------------------------
# DATASET ANALYSIS
# ----------------------------------

elif page == "Dataset Analysis":

    st.title("Exploratory Data Analysis")

    st.subheader("Dataset Preview")

    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Statistical Summary")

    st.dataframe(df.describe(), use_container_width=True)

    st.subheader("Missing Values")

    st.dataframe(df.isnull().sum().rename("Missing Values"))

    st.subheader("Correlation Heatmap")

    fig, ax = plt.subplots(figsize=(12, 7))

    sns.heatmap(
        df.corr(),
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        ax=ax
    )

    st.pyplot(fig)

    st.subheader("Median Income vs House Value")

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.scatter(
        df["MedInc"],
        df["MedHouseVal"],
        alpha=0.3
    )

    ax.set_xlabel("Median Income")
    ax.set_ylabel("Median House Value")

    st.pyplot(fig)


# ----------------------------------
# HOUSE PRICE PREDICTION
# ----------------------------------

elif page == "House Price Prediction":

    st.title("Predict House Value")

    st.write("Enter the following details to generate a prediction.")

    col1, col2 = st.columns(2)

    with col1:

        med_inc = st.slider(
            "Median Income",
            float(df["MedInc"].min()),
            float(df["MedInc"].max()),
            3.0
        )

        house_age = st.slider(
            "House Age",
            float(df["HouseAge"].min()),
            float(df["HouseAge"].max()),
            20.0
        )

        ave_rooms = st.slider(
            "Average Rooms",
            float(df["AveRooms"].min()),
            float(df["AveRooms"].max()),
            5.0
        )

        ave_bedrooms = st.slider(
            "Average Bedrooms",
            float(df["AveBedrms"].min()),
            float(df["AveBedrms"].max()),
            1.0
        )

    with col2:

        population = st.slider(
            "Population",
            float(df["Population"].min()),
            float(df["Population"].max()),
            1000.0
        )

        ave_occup = st.slider(
            "Average Occupancy",
            float(df["AveOccup"].min()),
            float(df["AveOccup"].max()),
            3.0
        )

        latitude = st.slider(
            "Latitude",
            float(df["Latitude"].min()),
            float(df["Latitude"].max()),
            34.0
        )

        longitude = st.slider(
            "Longitude",
            float(df["Longitude"].min()),
            float(df["Longitude"].max()),
            -118.0
        )

    # Create DataFrame with exactly the same feature names
    input_data = pd.DataFrame([{
        "MedInc": med_inc,
        "HouseAge": house_age,
        "AveRooms": ave_rooms,
        "AveBedrms": ave_bedrooms,
        "Population": population,
        "AveOccup": ave_occup,
        "Latitude": latitude,
        "Longitude": longitude
    }])

    if st.button("Predict House Price", type="primary"):

        # Generate prediction
        prediction = model.predict(input_data)[0]

        # Target values are in units of $100,000
        predicted_price = prediction * 100000

        st.success("Prediction generated!")

        st.metric(
            "Estimated House Value",
            f"${predicted_price:,.2f}"
        )

        st.caption(
            "This is a model estimate, not an actual property valuation."
        )
