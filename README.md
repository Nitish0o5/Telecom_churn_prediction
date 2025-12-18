# 📊 Telecom Customer Churn Prediction

This project focuses on predicting customer churn in the telecom industry using
Machine Learning techniques. Customer churn refers to customers who stop using
a company’s services. Identifying churn-prone customers helps telecom companies
take preventive actions to retain them.

---

## 🧠 Problem Statement
Telecom companies face significant revenue loss due to customer churn.
The goal of this project is to build a classification model that predicts whether
a customer is likely to churn based on their demographic, service usage, and
billing information.

---

## 📂 Dataset
- **Source:** Kaggle – Telco Customer Churn Dataset
- **Target Variable:** `Churn`
  - 0 → No Churn
  - 1 → Churn

### Key Features:
- Customer demographics (gender, senior citizen, partner)
- Account information (tenure, contract, payment method)
- Services used (internet service, phone service, streaming)
- Billing details (monthly charges, total charges)

---

## ⚙️ Technologies Used
- Python
- Pandas & NumPy
- Scikit-learn
- Matplotlib & Seaborn
- Streamlit (for deployment – optional)

---

## 🔄 Project Workflow
1. Data Loading & Exploration
2. Data Cleaning & Preprocessing
3. Categorical Encoding (Label Encoding)
4. Feature Scaling (StandardScaler)
5. Model Training (Logistic Regression)
6. Model Evaluation (Accuracy, Precision, Recall, F1-score, ROC-AUC)
7. Visualization (EDA & performance plots)

---

## 📈 Model Performance
- **Accuracy:** ~80%
- **ROC-AUC:** ~0.84
- Model performs well overall but recall for churners can be improved.

---

## ▶️ How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
