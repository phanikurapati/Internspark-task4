!pip install shap fairlearn -q

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference
)

# Load built-in dataset
data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

# Create a synthetic sensitive attribute
np.random.seed(42)
sensitive_feature = np.random.choice(
    ["Group A", "Group B"],
    size=len(X)
)

# Train-Test Split
X_train, X_test, y_train, y_test, sensitive_train, sensitive_test = train_test_split(
    X,
    y,
    sensitive_feature,
    test_size=0.2,
    random_state=42
)

# Train Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Performance Metrics
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))
print("ROC-AUC  :", roc_auc_score(y_test, y_prob))

# Feature Importance
importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nTop 10 Important Features:")
print(importance_df.head(10))

plt.figure(figsize=(10,6))
plt.barh(
    importance_df["Feature"].head(10),
    importance_df["Importance"].head(10)
)
plt.gca().invert_yaxis()
plt.title("Feature Importance")
plt.show()

# SHAP Explainability
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)

if isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
    shap.summary_plot(shap_values[:, :, 1], X_test)
else:
    shap.summary_plot(shap_values, X_test)

# Fairness Analysis
metric_frame = MetricFrame(
    metrics=accuracy_score,
    y_true=y_test,
    y_pred=y_pred,
    sensitive_features=sensitive_test
)

print("\nAccuracy by Group:")
print(metric_frame.by_group)

dpd = demographic_parity_difference(
    y_true=y_test,
    y_pred=y_pred,
    sensitive_features=sensitive_test
)

eod = equalized_odds_difference(
    y_true=y_test,
    y_pred=y_pred,
    sensitive_features=sensitive_test
)

print("\nDemographic Parity Difference:", dpd)
print("Equalized Odds Difference:", eod)

# Mitigation Recommendations
print("\nMitigation Recommendations:")
print("1. Balance training data across groups.")
print("2. Remove proxy variables causing indirect bias.")
print("3. Use fairness-aware learning methods.")
print("4. Monitor fairness metrics regularly.")
print("5. Conduct periodic bias audits.")
