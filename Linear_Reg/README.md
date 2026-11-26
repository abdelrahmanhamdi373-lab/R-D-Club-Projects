# Insurance Cost Prediction using Linear Regression

## Project Overview

This project aims to predict individual medical insurance costs (`charges`) using Machine Learning regression techniques.

The project explores the relationship between personal and lifestyle characteristics and insurance costs, using Simple Linear Regression and Multiple Linear Regression.

## Dataset Description

The dataset contains **1,338 records** and 7 columns:

| Feature | Description |
|---|---|
| age | Age of the individual |
| sex | Gender |
| bmi | Body Mass Index |
| children | Number of children |
| smoker | Smoking status |
| region | Residential region |
| charges | Individual medical insurance costs (Target) |

## Project Workflow

### 1. Data Inspection
- Loading the dataset using Pandas.
- Exploring dataset structure and statistical summaries.
- Checking missing values.
- Identifying duplicate records.

### 2. Data Cleaning
- Identifying duplicate records.
- Removing duplicate rows.
- Saving the cleaned dataset.

The dataset contains no missing values. One duplicate record was removed, resulting in **1,337 records**.

### 3. Exploratory Data Analysis (EDA)

The following visualizations and analyses were performed:

- Boxplots to detect potential outliers.
- Histograms to understand the distribution of insurance charges.
- Log transformation visualization using `np.log1p()`.
- Correlation analysis to explore relationships between numerical features and the target.

### 4. Outlier Detection

The Interquartile Range (IQR) method was used to identify outliers in:

- BMI
- Charges

Outliers were identified and analyzed but were not removed from the dataset.

### 5. Data Splitting

The dataset was divided into three subsets:

| Dataset | Percentage |
|---|---:|
| Training | 70% |
| Validation | 15% |
| Testing | 15% |

`train_test_split` was used with `random_state=42` to ensure reproducibility.

### 6. Feature Encoding

Categorical features were converted into numerical representations:

- **Ordinal Encoding:** Applied to `smoker` and `sex`.
- **One-Hot Encoding:** Applied to `region`.

The encoders were fitted on the training data and used to transform validation and test data to prevent data leakage.

## Model Development

Three regression models were developed and evaluated.

### 1. Simple Linear Regression – Smoker

- Feature: `smoker_encoded`
- Target: `charges`

This model explores the relationship between smoking status and insurance costs.

### 2. Simple Linear Regression – Age

- Feature: `age`
- Target: `charges`

This model investigates how age alone relates to insurance costs.

### 3. Multiple Linear Regression

All encoded features were used to predict insurance costs:

- age
- bmi
- children
- smoker_encoded
- sex_encoded
- region_northeast
- region_northwest
- region_southeast
- region_southwest

## Model Evaluation

The models were evaluated using the following metrics:

- **MAE (Mean Absolute Error):** Measures the average absolute prediction error.
- **MSE (Mean Squared Error):** Measures the average squared prediction error.
- **RMSE (Root Mean Squared Error):** Measures prediction error in the original target units.
- **R² Score:** Measures how much of the target variance is explained by the model.

### Validation Results

The Multiple Linear Regression model achieved the following validation results:

| Metric | Score |
|---|---:|
| MAE | 4568.99 |
| RMSE | 6675.34 |
| R² Score | 0.69 |

The Multiple Linear Regression model performed better than the tested Simple Linear Regression models.

### Final Test Evaluation

The selected Multiple Linear Regression model was evaluated on the unseen test dataset to assess its generalization performance.

*Final test metrics will be added after running the final evaluation.*

## Visualizations

The project includes:

- Feature distribution histograms.
- Outlier detection boxplots.
- Correlation heatmap.
- Smoker vs. Charges scatterplot.
- Age vs. Charges scatterplot.
- Actual vs. Predicted visualization.

## Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Project Structure

```text
Simple_Linear_reg/
│
├── Data/
│   ├── insurance.csv
│   ├── insurance_cleaned.csv
│   ├── train_encoded.csv
│   ├── validation_encoded.csv
│   └── test_encoded.csv
│
├── insurance_analysis.py
├── README.md
└── requirements.txt
```

## How to Run the Project

1. Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
```

2. Navigate to the project directory:

```bash
cd Simple_Linear_reg
```

3. Install the required libraries:

```bash
pip install -r requirements.txt
```

4. Run the Python script:

```bash
python insurance_analysis.py
```

## Conclusion

This project demonstrates a complete regression workflow, starting from data inspection and preprocessing to model training, evaluation, and visualization.
The results show that using multiple features improves insurance cost prediction compared with using a single feature.
---
**Project Type:** Machine Learning – Supervised Learning – Regression
**Algorithm:** Linear Regression