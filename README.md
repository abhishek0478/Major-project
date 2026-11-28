# Customer Purchase Prediction Using Machine Learning

## About the Project

This project focuses on predicting whether a customer will make another purchase within the next 90 days.

I used the Online Retail II dataset, which contains transaction records from a UK-based online retailer between 2009 and 2011. The idea was to use previous customer purchase behaviour to identify patterns that could help predict future purchases.

I built this project as part of my MCA major project, with the aim of understanding how machine learning can be applied to a real business problem.

## Application Preview

The project includes an interactive Streamlit application that allows users to enter customer purchase history and predict the likelihood of another purchase within the next 90 days.

### Customer Purchase Prediction Dashboard


<img width="287" height="403" alt="Screenshot 2026-11-22 193816" src="https://github.com/user-attachments/assets/d309698d-70c0-4e7d-b9df-7c9fe8557253" />


![Customer Purchase Prediction Dashboard](assets/screenshots/prediction_dashboard.png)


## Dataset

**Dataset:** Online Retail II  
**Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii)

The original dataset contains 1,067,371 transaction records across two Excel worksheets.

It includes information such as:
- Invoice number
- Product code and description
- Quantity purchased
- Invoice date
- Product price
- Customer ID
- Country

## Data Cleaning and Preparation

Before starting the analysis, I worked on cleaning the transaction data.

The following steps were performed:

- Removed records where Customer ID was missing.
- Excluded cancelled invoices.
- Removed transactions with zero or negative quantities.
- Removed records with zero or negative prices.
- Calculated the total value of each transaction.
- Grouped transaction records to create invoice-level data.

After cleaning, the transaction dataset contained 805,549 records.

The invoice-level dataset contained 36,969 records.

## Feature Engineering

One of the main parts of this project was converting transaction-level data into customer-level information.

I created customer snapshots at different points in time. Each snapshot represents the customer's purchasing behaviour up to that particular date.

The model uses the following features:

| Feature | Meaning |
|---|---|
| recency_days | Number of days since the customer's last purchase |
| total_invoices | Total number of historical invoices |
| frequency_90d | Number of purchases in the previous 90 days |
| frequency_180d | Number of purchases in the previous 180 days |
| monetary_180d | Total spending in the previous 180 days |

The target variable is `buys_again_90d`.

It indicates whether a customer made another purchase within the 90 days following the snapshot date.

The final snapshot dataset contains 22,306 observations.

## Model Development

I experimented with several classification algorithms to understand which approach worked better for this problem.

The models included:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- K-Nearest Neighbors
- XGBoost

After comparing the results, I selected XGBoost as the final model.

### Final XGBoost Configuration

| Parameter | Value |
|---|---:|
| n_estimators | 100 |
| max_depth | 4 |
| learning_rate | 0.05 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |
| random_state | 42 |
| Missing value handling | Median imputation |

I also experimented with different classification thresholds using the validation dataset and selected 0.35 for the final model.

## Model Evaluation

Since the project involves predicting future purchases, I used a chronological split rather than randomly dividing the observations.

| Dataset | Number of observations |
|---|---:|
| Training | 12,124 |
| Validation | 4,933 |
| Testing | 5,249 |

### Final Test Results

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 72.66% |
| Precision | 70.17% |
| Recall | 62.56% |
| F1 Score | 66.15% |
| PR-AUC | 76.20% |

These results are from the final test evaluation using the selected XGBoost model and the 0.35 classification threshold.

## Application

I also developed a Streamlit application to make the project easier to use.

The application provides an interface for working with the customer purchase prediction model without having to execute the notebook code manually.

To start the application:

```bash
streamlit run app.py
```

## Technologies Used

| Area | Tools |
|---|---|
| Programming | Python 3.8 |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Model Saving | Joblib |
| Application | Streamlit |
| Development | VS Code, Jupyter Notebook |

## Project Folder Structure

```text
Major-project/
│
├── app.py
├── model_evaluation.py
├── README.md
├── requirements.txt
├── requirements-lock.txt
├── setup.py
│
├── assets/
│   └── screenshots/
│       └── prediction_dashboard.png
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── customer_purchase_model.pkl
│   ├── decision_tree_model.pkl
│   ├── feature_columns.pkl
│   └── xgboost_model.pkl
│
├── notebook/
│   ├── EDA.ipynb
│   └── Model_training.ipynb
│
├── src/
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   │
│   ├── exception.py
│   ├── logger.py
│   └── utils.py
│
└── tests/
    ├── test_logger.py
    ├── test_model_trainer.py
    └── test_utils.py
```

## Running the Project Locally

Follow these steps to run the application on your system.

### 1. Clone the repository

```bash
git clone https://github.com/abhishek0478/Major-project.git
cd Major-project
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment (Windows)

```bash
venv\Scripts\activate
```

### 4. Install the required packages

```bash
pip install -r requirements.txt
```

### 5. Download the dataset

Download the Online Retail II dataset from the UCI Machine Learning Repository.

Place the original Excel file inside:

```text
data/raw/online_retail_II.xlsx
```

### 6. Start the Streamlit application

```bash
streamlit run app.py
```

## What I Learned

While working on this project, I got practical experience with:

- Working with a large retail transaction dataset.
- Cleaning real-world data and handling missing values.
- Aggregating transaction data at the customer level.
- Creating features based on historical purchasing behaviour.
- Training and comparing classification models.
- Understanding precision, recall, F1 score and PR-AUC.
- Selecting a classification threshold using validation data.
- Building a simple application using Streamlit.
- Organising Python code into reusable modules.

## Future Scope

There are several areas where this project can be improved further, including trying additional feature engineering techniques, exploring customer segmentation and deploying the application for wider use.

---

**Project:** Customer Purchase Prediction Using Machine Learning  
**Academic Programme:** Master of Computer Applications (MCA)
