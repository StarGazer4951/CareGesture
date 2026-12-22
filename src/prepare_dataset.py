import pandas as pd

# Load extracted landmark data
df = pd.read_csv("dataset/caregesture_full.csv")

# Select the 63 landmark coordinates
feature_columns = (
    [f"x{i}" for i in range(21)] +
    [f"y{i}" for i in range(21)] +
    [f"z{i}" for i in range(21)]
)

X = df[feature_columns]
y = df["meaning"]

# Combine features and target into a clean dataset
prepared_df = X.copy()
prepared_df["gesture"] = y

# Save prepared dataset
prepared_df.to_csv("dataset/prepared_gestures_full.csv", index=False)

print("Dataset preparation complete!")
print("Features:", X.shape)
print("Labels:", y.shape)
print("\nGesture distribution:")
print(y.value_counts())