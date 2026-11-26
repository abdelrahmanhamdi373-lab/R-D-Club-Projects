# ============================================================
# TITANIC SURVIVAL PREDICTION
# Model: Logistic Regression
# ============================================================

# 1) IMPORT LIBRARIES
# ------------------------------------------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    OrdinalEncoder,
    OneHotEncoder,
    StandardScaler
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# 2) LOAD DATA
# ------------------------------------------------------------
# Run this script from the project root folder:
# python Code/titanic_analysis.py

df = pd.read_csv("Data/Titanic-Dataset.csv")

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 2000)
pd.set_option("display.expand_frame_repr", False)


# 3) QUICK DATA UNDERSTANDING
# ------------------------------------------------------------
print("\n--- First 5 rows ---")
print(df.head())

print("\n--- Dataset information ---")
df.info()

print("\n--- Statistical summary ---")
print(df.describe())

print("\n--- Missing values ---")
print(df.isnull().sum())

print("\nDataset shape:", df.shape)
print("Duplicate rows:", df.duplicated().sum())

print("\nSurvival counts:")
print(df["Survived"].value_counts())

print("\nSurvival percentages:")
print((df["Survived"].value_counts(normalize=True) * 100).round(2))

print("\nSurvival rate by sex (%):")
print((df.groupby("Sex")["Survived"].mean() * 100).round(2))

print("\nSurvival rate by embarkation port (%):")
print((df.groupby("Embarked")["Survived"].mean() * 100).round(2))

# Correlation Heatmap
plt.figure(figsize=(9, 7))
sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap='coolwarm',
    fmt='.2f',
    linewidths=0.5
)
plt.title('Correlation Heatmap')
plt.show()

# 4) FEATURE ENGINEERING
# ------------------------------------------------------------
# Create useful features from existing columns.
# These operations do not learn statistics from the whole dataset.

df["Title"] = df["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)

df["Title"] = df["Title"].replace({
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs"
})

df["Title"] = df["Title"].where(
    df["Title"].isin(["Mr", "Mrs", "Miss", "Master"]),
    "Rare"
)

# Total number of family members travelling with the passenger,
# including the passenger.
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

# 1 means travelling alone; 0 means travelling with family.
df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

# 1 means a cabin value exists; 0 means it is missing.
df["HasCabin"] = df["Cabin"].notna().astype(int)

# Log transformation can reduce the effect of very large fares.
df["FareLog"] = np.log1p(df["Fare"])


# 5) SELECT TARGET AND FEATURES
# ------------------------------------------------------------
# PassengerId is an identifier, not a useful passenger characteristic.
# Name, Ticket and Cabin will not be fed directly to this baseline model.
# Name is used above to extract Title; Cabin is used to create HasCabin.

df = df.drop(columns=["PassengerId"])

X = df.drop(columns=["Survived"])
y = df["Survived"]


# 6) SPLIT DATA: TRAIN / VALIDATION / TEST
# ------------------------------------------------------------
# First, keep 15% for the final test set.
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.15,
    random_state=42,
    stratify=y
)

# Then split the remaining 85% into train and validation.
# 0.1765 of 85% is approximately 15% of the full dataset.
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.1765,
    random_state=42,
    stratify=y_train_val
)

print("\n--- Split sizes ---")
print("X_train:", X_train.shape)
print("X_val:  ", X_val.shape)
print("X_test: ", X_test.shape)


# 7) HANDLE MISSING VALUES
# ------------------------------------------------------------
# Learn the imputation values from TRAIN only.
# Apply those same values to validation and test.

age_median = X_train["Age"].median()
embarked_mode = X_train["Embarked"].mode()[0]

for data in (X_train, X_val, X_test):
    data["Age"] = data["Age"].fillna(age_median)
    data["Embarked"] = data["Embarked"].fillna(embarked_mode)

print("\nMissing values in train after imputation:", X_train.isnull().sum().sum())
print("Missing values in validation after imputation:", X_val.isnull().sum().sum())
print("Missing values in test after imputation:", X_test.isnull().sum().sum())


# 8) ENCODE CATEGORICAL FEATURES
# ------------------------------------------------------------

# 8.1) Sex: Ordinal Encoding
# The encoder is fitted on train only.
sex_encoder = OrdinalEncoder()

X_train[["Sex"]] = sex_encoder.fit_transform(X_train[["Sex"]])
X_val[["Sex"]] = sex_encoder.transform(X_val[["Sex"]])
X_test[["Sex"]] = sex_encoder.transform(X_test[["Sex"]])


# 8.2) Embarked: One-Hot Encoding
embarked_encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

embarked_train = embarked_encoder.fit_transform(X_train[["Embarked"]])
embarked_columns = embarked_encoder.get_feature_names_out(["Embarked"])

X_train[embarked_columns] = embarked_train
X_train = X_train.drop(columns=["Embarked"])

embarked_val = embarked_encoder.transform(X_val[["Embarked"]])
X_val[embarked_columns] = embarked_val
X_val = X_val.drop(columns=["Embarked"])

embarked_test = embarked_encoder.transform(X_test[["Embarked"]])
X_test[embarked_columns] = embarked_test
X_test = X_test.drop(columns=["Embarked"])


# 8.3) Title: One-Hot Encoding
title_encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)

title_train = title_encoder.fit_transform(X_train[["Title"]])
title_columns = title_encoder.get_feature_names_out(["Title"])

X_train[title_columns] = title_train
X_train = X_train.drop(columns=["Title"])

title_val = title_encoder.transform(X_val[["Title"]])
X_val[title_columns] = title_val
X_val = X_val.drop(columns=["Title"])

title_test = title_encoder.transform(X_test[["Title"]])
X_test[title_columns] = title_test
X_test = X_test.drop(columns=["Title"])


# 9) CHOOSE FEATURES FOR THE MODEL
# ------------------------------------------------------------
# Name, Ticket and Cabin are not included directly.
# Their useful information is partly represented by engineered features.

features = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Embarked_C",
    "Embarked_Q",
    "Embarked_S",
    "FamilySize",
    "IsAlone",
    "HasCabin",
    "FareLog"
] + list(title_columns)

X_train = X_train[features].copy()
X_val = X_val[features].copy()
X_test = X_test[features].copy()


# 10) FEATURE SCALING
# ------------------------------------------------------------
# Scale numeric columns only.
# Fit the scaler on train; use the same fitted scaler on validation/test.

numeric_features = [
    "Age",
    "Fare",
    "SibSp",
    "Parch",
    "Pclass",
    "FamilySize",
    "FareLog"
]

scaler = StandardScaler()

X_train[numeric_features] = scaler.fit_transform(
    X_train[numeric_features]
)

X_val[numeric_features] = scaler.transform(
    X_val[numeric_features]
)

X_test[numeric_features] = scaler.transform(
    X_test[numeric_features]
)


# 11) TRAIN LOGISTIC REGRESSION
# ------------------------------------------------------------
model = LogisticRegression()
model.fit(X_train, y_train)


# 12) VALIDATION PREDICTIONS
# ------------------------------------------------------------
# Use validation data to assess the model during development.
y_val_pred = model.predict(X_val)


# 13) EVALUATE THE MODEL
# ------------------------------------------------------------
print("\n--- Validation results ---")
print("Accuracy: ", accuracy_score(y_val, y_val_pred))
print("Precision:", precision_score(y_val, y_val_pred))
print("Recall:   ", recall_score(y_val, y_val_pred))
print("F1 Score: ", f1_score(y_val, y_val_pred))


# 14) CONFUSION MATRIX
# ------------------------------------------------------------
cm = confusion_matrix(y_val, y_val_pred)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Did not survive (0)", "Survived (1)"],
    yticklabels=["Did not survive (0)", "Survived (1)"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Logistic Regression - Validation Confusion Matrix")
plt.tight_layout()
plt.show()


# 15) FINAL TEST EVALUATION
# ------------------------------------------------------------
# Run this section only after finishing feature/model choices.
# The test set is kept separate from tuning decisions.

y_test_pred = model.predict(X_test)
print("\n--- Final test results ---")
print("Accuracy: ", accuracy_score(y_test, y_test_pred))
print("Precision:", precision_score(y_test, y_test_pred))
print("Recall:   ", recall_score(y_test, y_test_pred))
print("F1 Score: ", f1_score(y_test, y_test_pred))
# Test Confusion Matrix
cm_test = confusion_matrix(y_test, y_test_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm_test,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Did not survive (0)', 'Survived (1)'],
    yticklabels=['Did not survive (0)', 'Survived (1)']
)
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix - Test Set')
plt.tight_layout()
plt.show()