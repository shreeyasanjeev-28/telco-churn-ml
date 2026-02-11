# Telco Customer Churn Prediction

## Objective
The objective of this project is to predict whether a telecom customer will churn (Yes/No) using machine learning models.

---

## Dataset
Telco Customer Churn Dataset (Kaggle)

File used:
WA_Fn-UseC_-Telco-Customer-Churn.csv

---

## Data Cleaning Steps
- Dropped customerID column
- Converted TotalCharges to numeric
- Filled missing values using median
- Encoded target variable (Yes=1, No=0)
- Applied one-hot encoding for categorical variables

---

## Train / Validation Split
We used an 80/20 train-test split using sklearn's train_test_split function.
Stratified sampling was used to maintain class distribution.

---

## Models Used

### 1. Baseline Model
Logistic Regression

### 2. Improved Model
Random Forest Classifier (200 estimators)

---

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

---

## Results

Logistic Regression:
Accuracy ≈ 80-82%

Random Forest:
Accuracy ≈ 83-85%

Random Forest performed better due to its ability to handle non-linear relationships and feature interactions.

---

## Best Model
Random Forest Classifier

---

## How to Run

Install dependencies:
pip install pandas numpy matplotlib seaborn scikit-learn

Run training:
python train.py
