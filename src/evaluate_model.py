import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

# 1. Load training and testing datasets
train_df = pd.read_csv("dataset/train.csv")
test_df = pd.read_csv("dataset/test.csv")

# 2. Separate features and labels
X_train = train_df.drop("gesture", axis=1)
y_train = train_df["gesture"]

X_test = test_df.drop("gesture", axis=1)
y_test = test_df["gesture"]

# 3. Create Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

# 4. Train the model
model.fit(X_train, y_train)

# 5. Predict test samples
y_pred = model.predict(X_test)

# 6. Evaluate performance
print("\n--- FINAL MODEL EVALUATION ---")

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 7. Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

display.plot(xticks_rotation=45)
plt.title("Random Forest Confusion Matrix")
plt.tight_layout()
plt.show()

# 8. Save trained model
Path("models").mkdir(exist_ok=True)

joblib.dump(model, "models/caregesture_rf.pkl")

print("\nModel saved successfully!")