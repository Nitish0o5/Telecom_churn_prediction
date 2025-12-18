
# 📦 1. Import necessary libraries

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score


#  2. Load the dataset

df = pd.read_csv("C:\Studies\data mining\Telco-Customer-Churn.csv")


#  3. Data Exploration

print(df.head())
print(df.info())
print(df['Churn'].value_counts())

# 4. Data Cleaning
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

# Drop customerID since it's not useful for prediction
df = df.drop('customerID', axis=1)

# 5. Encode categorical variables
for column in df.columns:
    if df[column].dtype == np.object_:  # if column is categorical
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])

#  6. Split data into features & target
X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)


#  7. Feature scaling (important for Logistic Regression)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


#  8. Train Logistic Regression model

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)


#  9. Make predictions

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]  # for ROC-AUC


#  10. Evaluate model

print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("ROC-AUC Score:", roc_auc_score(y_test, y_proba))


#  11. Feature Importance (Coefficients)
coefficients = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_[0]
}).sort_values(by='Coefficient', ascending=False)

print("\nTop factors influencing churn:\n")
print(coefficients.head(10))


import joblib
# --- Save model and scaler ---
joblib.dump(model, 'churn_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(X.columns.tolist(), 'feature_names.pkl')
