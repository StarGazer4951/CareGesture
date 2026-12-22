import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

# Load training data
df = pd.read_csv("dataset/train.csv")

X_train = df.drop("gesture", axis=1)
y_train = df["gesture"]

# Cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Define models
models = {
    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=5))
    ]),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf", C=1))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
}

# Compare models
results = []

for name, model in models.items():

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=["accuracy", "f1_macro"]
    )

    accuracy = scores["test_accuracy"].mean()
    f1 = scores["test_f1_macro"].mean()

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro F1": f1
    })

    print(f"\n{name}")
    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(f1, 4))

# Final comparison
results_df = pd.DataFrame(results)

print("\n--- MODEL COMPARISON ---")
print(results_df.to_string(index=False))