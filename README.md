# E-Commerce Delivery Delay Prediction & Logistics Analytics

## Overview

An end-to-end machine learning project that predicts delivery delay risk using purchase-time order information and provides historical logistics insights through an interactive Streamlit dashboard.

## Dataset

[Brazilian E-Commerce Public Dataset — Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

- Orders analyzed: 96,470
- Delayed orders: 6,534
- Historical delay rate: 6.77%

## Key Features

- Exploratory data analysis and feature engineering.
- Chronological data splitting and preprocessing pipelines.
- Logistic Regression with balanced class weights.
- Validation-based threshold optimization.
- Interactive prediction, logistics analytics, and model performance dashboard.

## Model Performance

| Metric | Baseline LR | Final LR |
|---|---:|---:|
| Precision | 0.00% | 6.32% |
| Recall | 0.00% | 3.26% |
| F1-Score | 0.0000 | 0.0431 |
| ROC-AUC | 0.6977 | 0.7000 |
| Average Precision | 0.0666 | 0.0647 |

The model demonstrates moderate ranking ability but limited delay detection. It is an educational prototype with uncalibrated risk scores and is not production-ready.

## Tech Stack

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, Streamlit.

## Project Structure

```text
├── data/analytics/
├── notebooks/
├── src/
├── models/
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Run Locally

Clone the repository and execute the following commands using Python 3.14.5 and Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Reproduce Training

Download the Olist dataset and place `olist_orders_dataset.csv` and `olist_order_items_dataset.csv` inside `data/raw/`.

Create `data/processed/`, select the virtual environment as the notebook kernel, and run notebooks 01–05 sequentially from the `notebooks/` working directory.

Raw datasets are not required to run the Streamlit application.

## Version

v1.0.0 — Logistic Regression & Logistics Analytics.