import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

# Load test dataset
test_df = pd.read_csv("dataset/test.csv")

X_test = test_df.drop("gesture", axis=1)
y_test = test_df["gesture"]

# Load tuned model
model = joblib.load("models/caregesture_best.pkl")

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("\n--- TUNED MODEL EVALUATION ---")

print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=model.classes_
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=model.classes_
)

display.plot(xticks_rotation=45)
plt.title("Tuned Random Forest Confusion Matrix")
plt.tight_layout()
plt.show()