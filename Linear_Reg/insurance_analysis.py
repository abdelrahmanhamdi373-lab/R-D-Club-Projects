
# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 2. LOAD DATASET & DATA INSPECTION
# ============================================================

df = pd.read_csv('Data/insurance.csv')

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDataset Shape:")
print(df.shape)


# ============================================================
# 3. DATA CLEANING
# ============================================================

# Check duplicate rows
print("\nNumber of Duplicates:")
print(df.duplicated().sum())

print("\nDuplicate Rows:")
print(df[df.duplicated(keep=False)])

# Remove duplicate rows
df.drop_duplicates(inplace=True)

print("\nDuplicates After Cleaning:")
print(df.duplicated().sum())

print("\nShape After Cleaning:")
print(df.shape)

# Save cleaned dataset
df.to_csv("Data/insurance_cleaned.csv", index=False)


# ============================================================
# 4. OUTLIERS DETECTION & VISUALIZATION
# ============================================================

# Age Boxplot
plt.figure(figsize=(6, 4))
sns.boxplot(y=df['age'])
plt.title('Boxplot of Age')
plt.show()

# BMI Boxplot
plt.figure(figsize=(6, 4))
sns.boxplot(y=df['bmi'])
plt.title('Boxplot of BMI')
plt.show()

# Children Boxplot
plt.figure(figsize=(6, 4))
sns.boxplot(y=df['children'])
plt.title('Boxplot of Children')
plt.show()

# Charges Boxplot
plt.figure(figsize=(6, 4))
sns.boxplot(y=df['charges'])
plt.title('Boxplot of Charges')
plt.show()


# Detect BMI Outliers using IQR
Q1_bmi = df['bmi'].quantile(0.25)
Q3_bmi = df['bmi'].quantile(0.75)

IQR_bmi = Q3_bmi - Q1_bmi

lower_bmi = Q1_bmi - 1.5 * IQR_bmi
upper_bmi = Q3_bmi + 1.5 * IQR_bmi

outliers_bmi = df[
    (df['bmi'] < lower_bmi) |
    (df['bmi'] > upper_bmi)
]

print("\nBMI Outliers:", len(outliers_bmi))


# Detect Charges Outliers using IQR
Q1_charges = df['charges'].quantile(0.25)
Q3_charges = df['charges'].quantile(0.75)

IQR_charges = Q3_charges - Q1_charges

lower_charges = Q1_charges - 1.5 * IQR_charges
upper_charges = Q3_charges + 1.5 * IQR_charges

outliers_charges = df[
    (df['charges'] < lower_charges) |
    (df['charges'] > upper_charges)
]

print("\nCharges Outliers:", len(outliers_charges))

print("\nSmoker Distribution in Charges Outliers:")
print(outliers_charges['smoker'].value_counts())


# Charges Distribution
plt.figure(figsize=(8, 5))
sns.histplot(df['charges'], kde=True)
plt.title('Charges Distribution')
plt.show()

# Log Transformed Charges Distribution
plt.figure(figsize=(8, 5))
sns.histplot(np.log1p(df['charges']), kde=True)
plt.title('Log Transformed Charges')
plt.show()


# ============================================================
# 5. TRAIN / VALIDATION / TEST SPLIT
# ============================================================

train_val, test = train_test_split(
    df,
    test_size=0.15,
    random_state=42
)

train, val = train_test_split(
    train_val,
    test_size=0.1765,
    random_state=42
)

# Create independent copies
train = train.copy()
val = val.copy()
test = test.copy()

print("\nOriginal Dataset:", df.shape)
print("Train:", train.shape)
print("Validation:", val.shape)
print("Test:", test.shape)


# ============================================================
# 6. CATEGORICAL ENCODING
# ============================================================

# Encode Smoker
print("\nSmoker Categories:")
print(train['smoker'].unique())
print(train['smoker'].nunique())
print(train['smoker'].value_counts())

encoder = OrdinalEncoder(
    categories=[['no', 'yes']]
)

train['smoker_encoded'] = encoder.fit_transform(
    train[['smoker']]
)

val['smoker_encoded'] = encoder.transform(
    val[['smoker']]
)

test['smoker_encoded'] = encoder.transform(
    test[['smoker']]
)

print("\nSmoker Encoding:")
print(train[['smoker', 'smoker_encoded']].head())


# Encode Sex
print("\nSex Categories:")
print(train['sex'].unique())
print(train['sex'].nunique())
print(train['sex'].value_counts())

sex_encoder = OrdinalEncoder(
    categories=[['female', 'male']]
)

train['sex_encoded'] = sex_encoder.fit_transform(
    train[['sex']]
)

val['sex_encoded'] = sex_encoder.transform(
    val[['sex']]
)

test['sex_encoded'] = sex_encoder.transform(
    test[['sex']]
)


# Encode Region using OneHotEncoder
print("\nRegion Categories:")
print(train['region'].unique())
print(train['region'].nunique())
print(train['region'].value_counts())

region_encoder = OneHotEncoder(
    sparse_output=False,
    handle_unknown='ignore'
)

train_region = region_encoder.fit_transform(
    train[['region']]
)

val_region = region_encoder.transform(
    val[['region']]
)

test_region = region_encoder.transform(
    test[['region']]
)

region_columns = region_encoder.get_feature_names_out(['region'])

train[region_columns] = train_region
val[region_columns] = val_region
test[region_columns] = test_region


# Save encoded datasets
train.to_csv("Data/train_encoded.csv", index=False)
val.to_csv("Data/validation_encoded.csv", index=False)
test.to_csv("Data/test_encoded.csv", index=False)


# ============================================================
# 7. CORRELATION ANALYSIS
# ============================================================

correlation_features = [
    'age',
    'bmi',
    'children',
    'smoker_encoded',
    'sex_encoded',
    *region_columns,
    'charges'
]

correlation = train[correlation_features].corr()

print("\nCorrelation with Charges:")
print(correlation['charges'].sort_values(ascending=False))

plt.figure(figsize=(12, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap='coolwarm',
    fmt='.2f',
    linewidths=0.5
)

plt.title('Correlation Heatmap', fontsize=14)
plt.xticks(rotation=45, ha='right', fontsize=7)
plt.yticks(rotation=0, fontsize=7)
plt.tight_layout()
plt.show()


# ============================================================
# 8. SIMPLE LINEAR REGRESSION - SMOKER
# ============================================================

# Prepare Features and Target
X_train_smoker = train[['smoker_encoded']]
y_train = train['charges']

X_val_smoker = val[['smoker_encoded']]
y_val = val['charges']


# Create and Train Model
model_smoker = LinearRegression()

model_smoker.fit(X_train_smoker, y_train)


# Make Predictions
y_pred_smoker = model_smoker.predict(X_val_smoker)


# Evaluation Metrics
mae_smoker = mean_absolute_error(y_val, y_pred_smoker)
mse_smoker = mean_squared_error(y_val, y_pred_smoker)
rmse_smoker = np.sqrt(mse_smoker)
r2_smoker = r2_score(y_val, y_pred_smoker)

print("\n===== Simple Linear Regression - Smoker =====")
print(f"MAE: {mae_smoker:.2f}")
print(f"MSE: {mse_smoker:.2f}")
print(f"RMSE: {rmse_smoker:.2f}")
print(f"R2 Score: {r2_smoker:.2f}")


# Visualization: Smoker vs Charges
plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=train,
    x='smoker_encoded',
    y='charges'
)

smoker_line = pd.DataFrame({
    'smoker_encoded': [0, 1]
})

plt.plot(
    smoker_line['smoker_encoded'],
    model_smoker.predict(smoker_line),
    color='red'
)

plt.title('Simple Linear Regression - Smoker')
plt.xlabel('Smoker (0 = No, 1 = Yes)')
plt.ylabel('Charges')
plt.show()


# ============================================================
# 9. SIMPLE LINEAR REGRESSION - AGE
# ============================================================

# Prepare Features and Target
X_train_age = train[['age']]
X_val_age = val[['age']]


# Create and Train Model
model_age = LinearRegression()

model_age.fit(X_train_age, y_train)


# Make Predictions
y_pred_age = model_age.predict(X_val_age)


# Evaluation Metrics
mae_age = mean_absolute_error(y_val, y_pred_age)
mse_age = mean_squared_error(y_val, y_pred_age)
rmse_age = np.sqrt(mse_age)
r2_age = r2_score(y_val, y_pred_age)

print("\n===== Simple Linear Regression - Age =====")
print(f"MAE: {mae_age:.2f}")
print(f"MSE: {mse_age:.2f}")
print(f"RMSE: {rmse_age:.2f}")
print(f"R2 Score: {r2_age:.2f}")


# Visualization: Age vs Charges
plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=train,
    x='age',
    y='charges'
)

age_line = np.sort(train['age'].unique())

age_line_df = pd.DataFrame({
    'age': age_line
})

plt.plot(
    age_line,
    model_age.predict(age_line_df),
    color='red'
)

plt.title('Simple Linear Regression - Age')
plt.xlabel('Age')
plt.ylabel('Charges')
plt.show()


# ============================================================
# 10. MULTIPLE LINEAR REGRESSION - ALL FEATURES
# ============================================================

# Prepare Features and Target
X_train_multi = train.drop(
    ['charges', 'sex', 'smoker', 'region'],
    axis=1
)

X_val_multi = val.drop(
    ['charges', 'sex', 'smoker', 'region'],
    axis=1
)

y_train = train['charges']
y_val = val['charges']


# Create and Train Model
model_multi = LinearRegression()

model_multi.fit(X_train_multi, y_train)


# Make Predictions
y_pred_multi = model_multi.predict(X_val_multi)


# Evaluation Metrics
mae_multi = mean_absolute_error(y_val, y_pred_multi)
mse_multi = mean_squared_error(y_val, y_pred_multi)
rmse_multi = np.sqrt(mse_multi)
r2_multi = r2_score(y_val, y_pred_multi)

print("\n===== Multiple Linear Regression =====")
print(f"MAE: {mae_multi:.2f}")
print(f"MSE: {mse_multi:.2f}")
print(f"RMSE: {rmse_multi:.2f}")
print(f"R2 Score: {r2_multi:.2f}")


# Visualization: Actual vs Predicted
plt.figure(figsize=(8, 5))

plt.scatter(y_val, y_pred_multi)

plt.plot(
    [y_val.min(), y_val.max()],
    [y_val.min(), y_val.max()],
    color='red'
)

plt.xlabel('Actual Charges')
plt.ylabel('Predicted Charges')
plt.title('Actual vs Predicted - Multiple Linear Regression')
plt.show()


# ============================================================
# 11. FINAL EVALUATION ON TEST DATA
# ============================================================

# Prepare Test Features and Target
X_test = test.drop(
    ['charges', 'sex', 'smoker', 'region'],
    axis=1
)

y_test = test['charges']


# Make Final Predictions
y_test_pred = model_multi.predict(X_test)


# Final Evaluation Metrics
mae_test = mean_absolute_error(y_test, y_test_pred)
mse_test = mean_squared_error(y_test, y_test_pred)
rmse_test = np.sqrt(mse_test)
r2_test = r2_score(y_test, y_test_pred)

print("\n===== Final Test Evaluation =====")
print(f"MAE: {mae_test:.2f}")
print(f"MSE: {mse_test:.2f}")
print(f"RMSE: {rmse_test:.2f}")
print(f"R2 Score: {r2_test:.2f}")
