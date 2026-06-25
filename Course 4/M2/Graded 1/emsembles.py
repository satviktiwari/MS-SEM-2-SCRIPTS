import warnings
warnings.filterwarnings('ignore')

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score

# Load data
data = load_breast_cancer()
X = data.data
y = data.target

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=9001, stratify=y
)

# Random Forest Model
rf = RandomForestClassifier(
    class_weight='balanced',
    random_state=9001,
    n_estimators=100,
    max_depth=4
)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
y_pred_rf_proba = rf.predict_proba(X_test)[:, 1]

print("Random Forest Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))
print("\nRandom Forest Classification Report:")
print(classification_report(y_test, y_pred_rf))
print("Random Forest ROC AUC Score:", roc_auc_score(y_test, y_pred_rf_proba))

# LightGBM Model
from lightgbm import LGBMClassifier

lgbm = LGBMClassifier(
    class_weight='balanced',
    random_state=9001,
    verbose=-1,
    n_estimators=100,
    max_depth=2,
    learning_rate=0.1
)
lgbm.fit(X_train, y_train)
y_pred_lgbm = lgbm.predict(X_test)
y_pred_lgbm_proba = lgbm.predict_proba(X_test)[:, 1]

print("\nLightGBM Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_lgbm))
print("\nLightGBM Classification Report:")
print(classification_report(y_test, y_pred_lgbm))
print("LightGBM ROC AUC Score:", roc_auc_score(y_test, y_pred_lgbm_proba))
