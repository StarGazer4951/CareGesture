import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import classification_report

# Load training data only
df = pd.read_csv("dataset/train.csv")

X_train = df.drop("gesture", axis=1)
y_train = df["gesture"]

# Random Forest
rf = RandomForestClassifier(random_state=42)

# Parameters to test
param_grid = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2"],
    "class_weight": [None, "balanced"]
}

# Cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Search for the best configuration
search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_grid,
    n_iter=25,
    scoring="f1_macro",
    cv=cv,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("Starting hyperparameter tuning...")

search.fit(X_train, y_train)

print("\nBest Parameters:")
print(search.best_params_)

print("\nBest Cross-Validation Macro F1:")
print(search.best_score_)

# Save best model
joblib.dump(search.best_estimator_, "models/caregesture_best.pkl")

print("\nBest model saved successfully!")