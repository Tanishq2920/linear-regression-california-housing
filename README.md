# 🏠 California Housing Price Prediction

An end-to-end Machine Learning project that predicts median house values in California using **Linear Regression**.

The project explores data preprocessing, exploratory data analysis, model training, evaluation and interactive predictions through a Streamlit dashboard.

## 🚀 Project Overview

The objective is to predict the median house value of California districts based on various demographic and housing-related features.

This project implements Linear Regression using:
- NumPy (from scratch)
- Scikit-learn

It also includes an interactive Streamlit dashboard for dataset exploration and house value prediction.

## 📊 Dataset

**California Housing Dataset**

Source: Scikit-learn's built-in California Housing dataset.

Dataset information:
- Total records: 20,640
- Input features: 8
- Target variable: `MedHouseVal`

### Features

| Feature | Description |
|---|---|
| MedInc | Median income |
| HouseAge | Median house age |
| AveRooms | Average number of rooms |
| AveBedrms | Average number of bedrooms |
| Population | District population |
| AveOccup | Average household occupancy |
| Latitude | Geographic latitude |
| Longitude | Geographic longitude |

**Target:** `MedHouseVal` – Median house value, expressed in units of $100,000.

## 🧠 Algorithm: Linear Regression

Linear Regression is a supervised Machine Learning algorithm used for predicting continuous numerical values.

It models the relationship between input features and the target variable using a linear equation.

For multiple features:

ŷ = w₁x₁ + w₂x₂ + ... + wₙxₙ + b

Where:
- x = Input features
- w = Model weights
- b = Bias
- ŷ = Predicted output

### Training Process

1. Initialize weights and bias.
2. Generate predictions using forward propagation.
3. Calculate Mean Squared Error.
4. Calculate gradients using derivatives.
5. Update weights using Gradient Descent.
6. Repeat until the specified number of epochs is completed.

## ⚙️ Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Jupyter Notebook

## 📁 Project Structure

```text
linear-regression-california-housing/
│
├── data/
│
├── notebooks/
│   └── model_implementation.ipynb
│
├── src/
│   ├── __init__.py
│   ├── model.py
│   └── train_model.py
│
├── models/
│   └── linear_regression.pkl
│
├── results/
│   └── visualizations/
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 🔧 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Tanishq2920/linear-regression-california-housing.git
```

### 2. Navigate into the project

```bash
cd linear-regression-california-housing
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Running the Project

### Step 1: Train the model

```bash
python -m src.train_model
```

This trains the Scikit-learn Linear Regression model and saves it inside the `models/` directory.

### Step 2: Launch the Streamlit dashboard

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## 📈 Model Evaluation

The model is evaluated using the following metrics:

| Metric | Purpose |
|---|---|
| MAE | Measures average absolute prediction error |
| MSE | Measures average squared prediction error |
| RMSE | Measures the square root of MSE |
| R² Score | Measures the proportion of target variance explained by the model |

Actual evaluation values will be documented after running the experiments.

## 🖥️ Streamlit Dashboard

The interactive dashboard includes three sections:

### 1. Dashboard Overview
- Dataset statistics
- Model performance metrics
- Actual vs Predicted visualization

### 2. Dataset Analysis
- Dataset preview
- Statistical summary
- Missing value analysis
- Correlation heatmap
- Income vs House Value visualization

### 3. House Price Prediction
- Interactive input sliders
- User-defined housing features
- Real-time model prediction
- Estimated house value

## 🔬 Experiments

Planned experiments:

- Different learning rates.
- Different epoch counts.
- Feature scaling comparison.
- Different feature combinations.
- NumPy implementation vs Scikit-learn implementation.

## 🎯 Learning Objectives

Through this project, I aim to understand:

- Fundamentals of supervised learning.
- Linear Regression mathematics.
- Cost functions and Mean Squared Error.
- Gradient Descent and parameter optimization.
- Feature scaling and data preprocessing.
- Model evaluation techniques.
- Building interactive Machine Learning applications using Streamlit.

## 👨‍💻 Author

**Tanishq Malviya**

GitHub: [@Tanishq2920](https://github.com/Tanishq2920)

---

⭐ If you find this project useful, consider giving the repository a star!
