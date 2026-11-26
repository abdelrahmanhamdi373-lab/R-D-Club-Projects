Titanic Survival Prediction
A machine learning project that uses the Titanic passenger dataset to predict whether a passenger survived (Survived: 0 = No, 1 = Yes) using Logistic Regression.
Project Overview
The workflow covers: - Exploratory Data Analysis (EDA) - Missing-value handling - Train, validation, and test splitting - Categorical feature encoding - Feature engineering - Feature scaling - Logistic Regression training and validation evaluation
Dataset
Place Titanic-Dataset.csv inside the Data/ directory.
Expected project structure:
Logistic_reg/
├── Code/
│   └── titanic_analysis.py
├── Data/
│   └── Titanic-Dataset.csv
├── README.md
└── requirements.txt
The dataset should include the target column Survived and passenger attributes such as Pclass, Sex, Age, SibSp, Parch, Fare, Name, Cabin, and Embarked.
Feature Engineering
The current workflow creates the following features:
Feature                             Description
Title                             Extracted from Name, then grouped into Mr, Mrs, Miss, Master, and Rare
FamilySize                        SibSp + Parch + 1
IsAlone                           1 if the passenger travelled alone, otherwise 0
HasCabin                          1 if a cabin value is present, otherwise 0
FareLog                           Log transformation of Fare using numpy.log1p
Sex is encoded using OrdinalEncoder. Embarked and Title are encoded using OneHotEncoder.
The numeric features are scaled using StandardScaler. The scaler is fitted on the training data and then applied to the validation and test data.
Installation
Clone or download this repository.
Make sure the dataset is located at Data/Titanic-Dataset.csv.
Create and activate a virtual environment (recommended).
Install the dependencies:
pip install -r requirements.txt
Run the Project
From the project root, run:
python Code/titanic_analysis.py
If your script is stored in a different location, adjust the command accordingly.
Model Evaluation
The model is evaluated on the validation set using: - Accuracy - Precision - Recall - F1-score - Confusion matrix
Current Validation Results
The latest reported validation results after feature engineering are:
Metric         Score
Accuracy      85.07% Precision     76.67% Recall        88.46% F1-score      82.14%
These are validation results, not final test-set results. The test set should remain unused during feature selection and model tuning, and should be evaluated only after the workflow and model choices are finalized.
Notes
The current preprocessing code fills missing Age and Embarked values before splitting the dataset. For a leakage-safe final workflow, calculate imputation values using the training set only, then apply those values to validation and test sets.
Keep all learned preprocessing steps (encoders and scalers) fitted on training data only.
Results may vary if the split, preprocessing, or model configuration changes.
Technologies
Python
pandas
NumPy
Matplotlib
Seaborn
scikit-learn