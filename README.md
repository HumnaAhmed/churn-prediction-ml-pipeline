# 📊 Customer Churn Prediction (End-to-End ML Pipeline)

## 🎯 Task Objective

Build an end-to-end machine learning pipeline to predict whether a customer will **churn (leave the company)** or not.

The goal is to create a **production-ready ML system** using Scikit-learn Pipeline API with preprocessing, model training, hyperparameter tuning, and model export.

---

## 📁 Dataset

**Telco Customer Churn Dataset (IBM)**

Source:
https://github.com/IBM/telco-customer-churn

### Features Used:

- gender – Customer gender
- SeniorCitizen – Whether customer is senior citizen
- Partner – Has partner or not
- Dependents – Has dependents or not
- tenure – Number of months with company
- PhoneService – Has phone service
- MultipleLines – Multiple lines service
- InternetService – Internet provider type
- OnlineSecurity – Online security service
- OnlineBackup – Backup service
- DeviceProtection – Device protection
- TechSupport – Technical support
- StreamingTV – TV streaming service
- StreamingMovies – Movie streaming service
- Contract – Contract type
- PaperlessBilling – Paperless billing
- PaymentMethod – Payment method
- MonthlyCharges – Monthly bill amount
- TotalCharges – Total charged amount

### Target Variable:

- Churn
  - **0 → Customer will stay**
  - **1 → Customer will leave**

---

## 🛠 Tools & Technologies

- Python
- Pandas, NumPy
- Scikit-learn
- Pipeline API
- GridSearchCV
- Joblib (Model saving)

---

## ⚙️ Project Workflow

### 1️⃣ Data Loading
- Loaded dataset using Pandas
- Explored shape and structure

### 2️⃣ Data Cleaning
- Handled missing values in `TotalCharges`
- Converted target variable (Yes/No → 1/0)
- Removed unnecessary columns (customerID)

### 3️⃣ Preprocessing
- Numerical features → StandardScaler
- Categorical features → OneHotEncoder

### 4️⃣ Pipeline Creation
- Combined preprocessing + model into single pipeline

### 5️⃣ Model Training
- Logistic Regression
- Random Forest Classifier

### 6️⃣ Hyperparameter Tuning
- Used GridSearchCV
- Tested multiple parameters automatically

### 7️⃣ Model Evaluation
- Accuracy Score
- Confusion Matrix
- Classification Report

### 8️⃣ Model Export
- Saved trained pipeline using Joblib

---

## 🤖 Models Applied

### 1. Logistic Regression
- Simple linear classifier
- Good for baseline performance

### 2. Random Forest Classifier
- Ensemble model
- Better accuracy and robustness

---

## 📊 Key Results

- Model successfully predicts customer churn behavior
- Random Forest performed better than Logistic Regression
- GridSearchCV automatically selected best parameters
- Pipeline ensures **end-to-end automation**

---

## 🔍 Insights

- Monthly charges and contract type strongly influence churn
- Customers with month-to-month contracts are more likely to leave
- Long tenure customers are more loyal
- Fiber optic internet users show higher churn tendency

---

## 💾 Output Files

- `main.py` → Full ML pipeline code
- `churn_pipeline_model.pkl` → Trained model (production ready)
- `README.md` → Project documentation

---

## 🚀 Real-World Use

This model can be used by companies to:

- Identify risky customers
- Reduce customer loss
- Improve retention strategies
- Increase business profit

---

## 📌 Skills Learned

- Machine Learning Pipelines
- Data Preprocessing
- Feature Engineering
- Model Selection
- Hyperparameter Tuning
- Model Deployment Basics