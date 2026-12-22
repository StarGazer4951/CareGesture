import joblib
import pandas as pd

# Load trained model
model = joblib.load("models/caregesture_rf.pkl")

# Load training dataset
df = pd.read_csv("dataset/train.csv")

print("\n--- MODEL CLASSES ---")
print(model.classes_)

print("\n--- FEATURE COUNT ---")
print(model.n_features_in_)

print("\n--- TRAINING FEATURE COLUMNS ---")
print(df.drop("gesture", axis=1).columns.tolist())

print("\n--- MODEL FILE LOADED SUCCESSFULLY ---")