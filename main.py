# ==============================
# Telco Customer Churn Pipeline
# End-to-End ML Project
# ==============================

import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# ------------------------------
# 1. LOAD DATA
# ------------------------------
# Dataset source (IBM Telco Churn dataset)
df = pd.read_csv("dataset.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# ------------------------------
# 2. DATA CLEANING
# ------------------------------

# Convert TotalCharges to numeric (it has spaces in dataset)
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Fill missing values
df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

# Drop customerID (not useful)
df.drop('customerID', axis=1, inplace=True)

# Target encoding: Yes/No → 1/0
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# ------------------------------
# 3. SPLIT FEATURES & TARGET
# ------------------------------
X = df.drop('Churn', axis=1)
y = df['Churn']

# Identify categorical & numerical columns
categorical_cols = X.select_dtypes(include=['object']).columns
numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns

# ------------------------------
# 4. PREPROCESSING PIPELINE
# ------------------------------

# Numeric: Scaling
numeric_transformer = StandardScaler()

# Categorical: OneHotEncoding
categorical_transformer = OneHotEncoder(handle_unknown='ignore')

# Combine preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ]
)

# ------------------------------
# 5. TRAIN-TEST SPLIT
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------
# 6. MODELS + PIPELINE
# ------------------------------

pipe = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000))
])

# ------------------------------
# 7. GRID SEARCH (Logistic + RandomForest)
# ------------------------------

param_grid = [
    {
        'classifier': [LogisticRegression(max_iter=1000)],
        'classifier__C': [0.1, 1, 10]
    },
    {
        'classifier': [RandomForestClassifier()],
        'classifier__n_estimators': [100, 200],
        'classifier__max_depth': [5, 10, None]
    }
]

grid = GridSearchCV(
    pipe,
    param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

# Train model
grid.fit(X_train, y_train)

# ------------------------------
# 8. BEST MODEL
# ------------------------------
print("\nBest Parameters:", grid.best_params_)

best_model = grid.best_estimator_

# ------------------------------
# 9. EVALUATION
# ------------------------------
y_pred = best_model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ------------------------------
# 10. SAVE MODEL
# ------------------------------
joblib.dump(best_model, "churn_pipeline_model.pkl")

print("\nModel saved successfully as churn_pipeline_model.pkl")