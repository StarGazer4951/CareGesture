import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load the prepared dataset
df = pd.read_csv("dataset/prepared_gestures_full.csv")

# 2. Separate features and target
X = df.drop("gesture", axis=1)
y = df["gesture"]

# 3. Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Combine features and labels
train_df = X_train.copy()
train_df["gesture"] = y_train

test_df = X_test.copy()
test_df["gesture"] = y_test

# 5. Save both datasets
train_df.to_csv("dataset/train.csv", index=False)
test_df.to_csv("dataset/test.csv", index=False)

# 6. Display results
print("Dataset splitting completed!")

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTraining distribution:")
print(y_train.value_counts())

print("\nTesting distribution:")
print(y_test.value_counts())