from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression, LinearRegression, Lasso, Ridge
from sklearn.metrics import classification_report, mean_squared_error, accuracy_score
import numpy as np

# ===== BREAST CANCER CLASSIFICATION (Questions 1-3) =====
print("=" * 60)
print("BREAST CANCER CLASSIFICATION")
print("=" * 60)

# Load dataset
cancer_data = load_breast_cancer()
X_cancer = cancer_data.data
y_cancer = cancer_data.target

# Train-test split
X_train_cancer, X_test_cancer, y_train_cancer, y_test_cancer = train_test_split(
    X_cancer, y_cancer, test_size=0.2, random_state=9001
)

# Scale data
scaler_cancer = MinMaxScaler()
X_train_cancer_scaled = scaler_cancer.fit_transform(X_train_cancer)
X_test_cancer_scaled = scaler_cancer.transform(X_test_cancer)

# Logistic Regression with default solver
log_reg = LogisticRegression()
log_reg.fit(X_train_cancer_scaled, y_train_cancer)

# Predictions
y_pred_cancer = log_reg.predict(X_test_cancer_scaled)

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test_cancer, y_pred_cancer))

# Calculate and display accuracy
accuracy = accuracy_score(y_test_cancer, y_pred_cancer)
print(f"\nAccuracy: {accuracy:.4f}")

# Find feature with highest magnitude coefficient
feature_names = cancer_data.feature_names
coefficients = log_reg.coef_[0]
max_coef_idx = np.argmax(np.abs(coefficients))
max_coef_feature = feature_names[max_coef_idx]
max_coef_value = coefficients[max_coef_idx]
print(f"\nFeature with highest magnitude coefficient: {max_coef_feature}")
print(f"Coefficient value: {max_coef_value:.4f}")

# ===== DIABETES REGRESSION (Questions 4-5) =====
print("=" * 60)
print("DIABETES REGRESSION")
print("=" * 60)

# Load dataset
diabetes_data = load_diabetes()
X_diabetes = diabetes_data.data
y_diabetes = diabetes_data.target

# Train-test split
X_train_diabetes, X_test_diabetes, y_train_diabetes, y_test_diabetes = train_test_split(
    X_diabetes, y_diabetes, test_size=0.2, random_state=9001
)

# Scale data
scaler_diabetes = MinMaxScaler()
X_train_diabetes_scaled = scaler_diabetes.fit_transform(X_train_diabetes)
X_test_diabetes_scaled = scaler_diabetes.transform(X_test_diabetes)

# 1. Linear Regression (No Regularization)
print("\n1. Linear Regression (No Regularization)")
lr_model = LinearRegression()
lr_model.fit(X_train_diabetes_scaled, y_train_diabetes)
y_pred_lr = lr_model.predict(X_test_diabetes_scaled)
mse_lr = mean_squared_error(y_test_diabetes, y_pred_lr)
print(f"   MSE: {mse_lr:.4f}")
print(f"   Coefficients: {lr_model.coef_}")

# 2. Lasso Regression (L1 Regularization, alpha=1)
print("\n2. Lasso Regression (L1 Regularization, alpha=1)")
lasso_model = Lasso(alpha=1, random_state=9001)
lasso_model.fit(X_train_diabetes_scaled, y_train_diabetes)
y_pred_lasso = lasso_model.predict(X_test_diabetes_scaled)
mse_lasso = mean_squared_error(y_test_diabetes, y_pred_lasso)
print(f"   MSE: {mse_lasso:.4f}")
print(f"   Coefficients: {lasso_model.coef_}")

# 3. Ridge Regression (L2 Regularization, alpha=1)
print("\n3. Ridge Regression (L2 Regularization, alpha=1)")
ridge_model = Ridge(alpha=1, random_state=9001)
ridge_model.fit(X_train_diabetes_scaled, y_train_diabetes)
y_pred_ridge = ridge_model.predict(X_test_diabetes_scaled)
mse_ridge = mean_squared_error(y_test_diabetes, y_pred_ridge)
print(f"   MSE: {mse_ridge:.4f}")
print(f"   Coefficients: {ridge_model.coef_}")

# Compare MSE values
print("\n" + "=" * 60)
print("MSE Comparison:")
print(f"No Regularization (Linear Regression): {mse_lr:.4f}")
print(f"L1 Regularization (Lasso): {mse_lasso:.4f}")
print(f"L2 Regularization (Ridge): {mse_ridge:.4f}")

mse_values = {'No Regularization': mse_lr, 'L1 (Lasso)': mse_lasso, 'L2 (Ridge)': mse_ridge}
lowest_mse_model = min(mse_values, key=mse_values.get)
print(f"\nModel with lowest MSE: {lowest_mse_model} = {mse_values[lowest_mse_model]:.4f}")

# Count features eliminated by L1 regularization
eliminated_features = np.sum(lasso_model.coef_ == 0)
total_features = len(lasso_model.coef_)
print("\n" + "=" * 60)
print("L1 Regularization (Lasso) Feature Elimination:")
print(f"Total features: {total_features}")
print(f"Features eliminated (coefficient = 0): {eliminated_features}")
print(f"Features retained: {total_features - eliminated_features}")
