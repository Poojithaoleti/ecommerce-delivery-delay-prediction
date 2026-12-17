import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import date, time, timedelta

from pathlib import Path


#Configure browser title, icon and layout
st.set_page_config(
    page_title="E-Commerce Delivery Delay Predictor",
    page_icon="🚚",
    layout="wide"
)

# Model path
#__file__  --Path of the current Python script
#Path(__file__) --Converts it into a Path object
#resolve  --Resolves the absolute path
#.parent --returns the containing directory

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "models" / "logistic_regression_final.joblib"
)



# Load model artifact
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


artifact = load_model()

model = artifact["pipeline"]
threshold = artifact["threshold"]
feature_columns = artifact["feature_columns"]
test_metrics = artifact["test_metrics"]

#The first call executes load_model() and caches the returned object.
#  Subsequent calls can reuse that object while the cache remains valid.
#This improves application efficiency.

ANALYTICS_DIR = BASE_DIR / "data" / "analytics"

KPI_PATH = ANALYTICS_DIR / "historical_kpis.csv"

MONTHLY_PATH = ANALYTICS_DIR / "monthly_delay_statistics.csv"

PERFORMANCE_PATH = ANALYTICS_DIR / "model_performance.csv"

@st.cache_data
def load_kpi_data():
    return pd.read_csv(KPI_PATH)


@st.cache_data
def load_monthly_data():
    return pd.read_csv(MONTHLY_PATH)


@st.cache_data
def load_performance_data():
    return pd.read_csv(
        PERFORMANCE_PATH,
        index_col=0
    )


#Display the main heading
st.title("E-Commerce Delivery Delay Prediction")

#Display a secondary heading
st.subheader("Logistics Analytics & Machine Learning")

#Display text, data and other supported objects
st.write(
    "Predict delivery delay risk using order details."
)

prediction_tab, analytics_tab, performance_tab = st.tabs([
    "Delivery Prediction",
    "Logistics Analytics",
    "Model Performance"
])


#Instead of asking the user to manually enter all eight features, we will derive some of them automatically.


with prediction_tab:

    st.divider() #creates a horizontal seperator

    st.header("Enter Order Details") #creates a section header

    with st.form("order_prediction_form"): #creates input widgets together

        col1, col2 = st.columns(2) #creates two columns side by side

        with col1:

            total_price = st.number_input(  #accepts numerical input
                "Total Order Price (R$)",
                min_value=0.0,
                value=100.0,
                step=10.0
            )

            total_freight = st.number_input(
                "Total Freight Value (R$)",
                min_value=0.0,
                value=15.0,
                step=1.0
            )

            item_count = st.number_input(
                "Number of Items",
                min_value=1,
                value=1,
                step=1
            )

        with col2:

            purchase_date = st.date_input( #accepts a date
                "Purchase Date",
                value=date.today()
            )

            purchase_time = st.time_input( #accepts a time
                "Purchase Time",
                value=time(12, 0)
            )

            estimated_delivery_date = st.date_input(
                "Promised Delivery Date",
                value=date.today() + timedelta(days=20)
            )

        submitted = st.form_submit_button(  #submits the form
            "Predict Delivery Risk"
        )
    #Streamlit reruns the script when a widget value changes.

    if submitted:

        if estimated_delivery_date < purchase_date:

            st.error(
                "Promised delivery date cannot be before purchase date."
            )

        else:

            purchase_month = purchase_date.month

            purchase_dayofweek = purchase_date.weekday()

            purchase_hour = purchase_time.hour

            is_weekend = int(purchase_dayofweek >= 5)

            promised_delivery_days = (
                estimated_delivery_date - purchase_date
            ).days

            input_data = pd.DataFrame([{
                "total_price": total_price,
                "total_freight": total_freight,
                "item_count": item_count,
                "purchase_month": purchase_month,
                "purchase_dayofweek": purchase_dayofweek,
                "purchase_hour": purchase_hour,
                "is_weekend": is_weekend,
                "promised_delivery_days": promised_delivery_days
            }])

            input_data = input_data[feature_columns]
                    # Generate prediction score
            delay_score = float(
                model.predict_proba(input_data)[0, 1]
            )

            # Apply tuned classification threshold
            prediction = int(delay_score >= threshold)

            # Display prediction results
            st.divider()

            st.header("Prediction Results")

            result_col1, result_col2, result_col3 = st.columns(3)

            #st.metric() displays a key numerical result
            result_col1.metric(
                "Delay Risk Score",
                f"{delay_score:.4f}"
            )

            result_col2.metric(
                "Classification Threshold",
                f"{threshold:.4f}"
            )

            result_col3.metric(
                "Predicted Class",
                "Delayed" if prediction == 1 else "Non-Delayed"
            )

            #displays a progress bar
            st.progress(delay_score)

            if prediction == 1:

                st.warning(
                    "This order has been flagged as at risk of delay."
                )

            else:

                st.success(
                    "This order has not been flagged as at risk of delay."
                )

            #supporting text
            st.caption(
                "The risk score is a model output, not a calibrated "
                "probability of delivery delay."
            )

            st.info(
                "This is an educational prototype trained on historical "
                "Olist data. The model has limited delay detection ability."
            )

            with st.expander("View Generated Model Features"):

                st.dataframe(input_data)
with analytics_tab:

    st.header("Historical Logistics Analytics")

    if not KPI_PATH.exists() or not MONTHLY_PATH.exists():

        st.warning(
            "Historical analytics files are unavailable."
        )

    else:

        kpi_data = load_kpi_data().iloc[0]

        monthly_delay = load_monthly_data()

        total_orders = int(kpi_data["total_orders"])

        delayed_count = int(kpi_data["delayed_orders"])

        on_time_count = int(kpi_data["non_delayed_orders"])

        delay_rate = float(kpi_data["delay_rate"])

        avg_delivery_duration = float(
            kpi_data["avg_delivery_duration"]
        )

        # Historical KPIs
        kpi1, kpi2, kpi3, kpi4 = st.columns(4)

        kpi1.metric(
            "Delivered Orders",
            f"{total_orders:,}"
        )

        kpi2.metric(
            "Delayed Orders",
            f"{delayed_count:,}"
        )

        kpi3.metric(
            "Delay Rate",
            f"{delay_rate:.2f}%"
        )

        kpi4.metric(
            "Avg. Delivery Duration",
            f"{avg_delivery_duration:.2f} days"
        )

        st.caption(
            "Historical Olist delivered orders from 2016–2018."
        )

        # Delivery status distribution
        st.divider()

        st.subheader("Delivery Status Distribution")

        status_distribution = pd.DataFrame({
            "Delivery Status": [
                "Non-Delayed",
                "Delayed"
            ],
            "Orders": [
                on_time_count,
                delayed_count
            ]
        })

        st.bar_chart(
            status_distribution,
            x="Delivery Status",
            y="Orders"
        )

        # Monthly delay statistics
        st.divider()

        st.subheader("Delay Rate by Purchase Month")

        st.line_chart(
            monthly_delay,
            x="Month",
            y="Delay Rate (%)"
        )

        with st.expander("View Monthly Statistics"):

            st.dataframe(monthly_delay)

        st.caption(
            "Monthly rates combine observations across all "
            "available years and do not establish causation."
        )

with performance_tab:

    st.header("Machine Learning Model Performance")

    st.write("Model:", artifact["model_name"])
    st.write("Version:", artifact["version"])

    st.write(
        "Classification Threshold:",
        round(threshold, 4)
    )

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric(
        "Accuracy",
        f"{test_metrics['Accuracy']:.2%}"
    )

    metric2.metric(
        "Precision",
        f"{test_metrics['Precision']:.2%}"
    )

    metric3.metric(
        "Recall",
        f"{test_metrics['Recall']:.2%}"
    )

    metric4, metric5, metric6 = st.columns(3)

    metric4.metric(
        "F1-Score",
        f"{test_metrics['F1-Score']:.4f}"
    )

    metric5.metric(
        "ROC-AUC",
        f"{test_metrics['ROC-AUC']:.4f}"
    )

    metric6.metric(
        "Average Precision",
        f"{test_metrics['Average Precision']:.4f}"
    )

    st.divider()

    st.subheader("Model Comparison")

    if PERFORMANCE_PATH.exists():

        performance_data = load_performance_data()

        st.dataframe(
            performance_data.round(4)
        )

        chart_data = performance_data[
            ["Precision", "Recall", "F1-Score"]
        ].copy()

        chart_data = chart_data.rename(index={
            "Majority-Class Baseline": "Majority Baseline",
            "Original Logistic Regression": "Original LR",
            "Final Weighted and Tuned Model": "Final LR"
            })

        st.bar_chart(
            chart_data,
            stack=False,
            horizontal=True
        )
    else:

        st.warning(
            "Model comparison file is unavailable."
        )

    st.warning(
        "Although the model achieves high accuracy, "
        "its recall is low. It is an educational prototype "
        "and is not suitable for production logistics decisions."
    )