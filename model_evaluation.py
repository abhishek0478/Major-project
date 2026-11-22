import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# --------------------------------------------------
# 1. Project Paths and Model Loading
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "xgboost_model.pkl"
DATA_PATH = BASE_DIR / "data" / "processed" / "customer_snapshots.csv"
FEATURE_PATH = BASE_DIR / "models" / "feature_columns.pkl"

THRESHOLD = 0.35


# --------------------------------------------------
# 2. Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Model Performance Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Model Performance Dashboard")

st.write(
    "Evaluation of the final XGBoost model for predicting "
    "customer repeat purchases within the next 90 days."
)


# --------------------------------------------------
# 3. Check and Load Files
# --------------------------------------------------

if not MODEL_PATH.exists():
    st.error("XGBoost model not found in the models folder.")
    st.stop()

if not DATA_PATH.exists():
    st.error("Customer snapshot dataset not found.")
    st.stop()

if not FEATURE_PATH.exists():
    st.error("Feature columns file not found.")
    st.stop()

model = joblib.load(MODEL_PATH)
features = joblib.load(FEATURE_PATH)

snapshots = pd.read_csv(
    DATA_PATH,
    parse_dates=["snapshot_date"]
)


# --------------------------------------------------
# 4. Prepare Final Test Dataset
# --------------------------------------------------

test = snapshots[
    snapshots["snapshot_date"] == pd.Timestamp("2011-09-01")
].copy()

if test.empty:
    st.error("September 2011 test data not found.")
    st.stop()

X_test = test[features]
y_test = test["buys_again_90d"]


# --------------------------------------------------
# 5. Generate Predictions
# --------------------------------------------------

probabilities = model.predict_proba(X_test)[:, 1]

predictions = (
    probabilities >= THRESHOLD
).astype(int)


# --------------------------------------------------
# 6. Calculate Performance Metrics
# --------------------------------------------------

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions)
recall = recall_score(y_test, predictions)
f1 = f1_score(y_test, predictions)

pr_auc = average_precision_score(
    y_test,
    probabilities
)


# --------------------------------------------------
# 7. Display Performance Metrics
# --------------------------------------------------

st.subheader("Final Model Performance")

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Accuracy", f"{accuracy:.2%}")
col2.metric("Precision", f"{precision:.2%}")
col3.metric("Recall", f"{recall:.2%}")
col4.metric("F1 Score", f"{f1:.2%}")
col5.metric("PR-AUC", f"{pr_auc:.2%}")

st.caption(
    f"Selected model: XGBoost | "
    f"Decision threshold: {THRESHOLD:.2f} | "
    f"Test snapshot: September 2011"
)


# --------------------------------------------------
# 8. Confusion Matrix
# --------------------------------------------------

st.divider()
st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test, predictions)

fig, ax = plt.subplots(figsize=(6, 4))

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Repeat Purchase", "Repeat Purchase"]
).plot(
    ax=ax,
    cmap="Blues",
    values_format="d"
)

plt.xticks(rotation=15)
st.pyplot(fig)
plt.close(fig)


# --------------------------------------------------
# 9. Prediction Probability Distribution
# --------------------------------------------------

st.divider()
st.subheader("Prediction Probability Distribution")

chart_data = pd.DataFrame({
    "Probability": probabilities,
    "Actual Outcome": y_test.to_numpy()
})

average_probabilities = (
    chart_data.groupby("Actual Outcome")["Probability"]
    .mean()
    .rename(index={
        0: "No Repeat Purchase",
        1: "Repeat Purchase"
    })
)

st.bar_chart(average_probabilities)

st.caption(
    "Bars show the average predicted purchase probability "
    "for customers in each actual outcome group."
)


# --------------------------------------------------
# 10. Final Evaluation Information
# --------------------------------------------------

st.divider()

st.subheader("Evaluation Summary")

st.write(
    f"""
    - **Test customers:** {len(y_test):,}
    - **Correct predictions:** {(predictions == y_test.to_numpy()).sum():,}
    - **Repeat purchasers correctly identified:** {cm[1, 1]:,}
    - **Repeat purchasers missed:** {cm[1, 0]:,}
    - **Decision threshold:** {THRESHOLD}
    """
)

st.info(
    "These results represent the final XGBoost model "
    "evaluated on the September 2011 test snapshot. "
    "The test set was not used for model selection or threshold tuning."
)