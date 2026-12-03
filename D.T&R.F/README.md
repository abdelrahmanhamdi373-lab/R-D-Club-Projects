# Titanic Survival Prediction — End-to-End Machine Learning Pipeline

A structured, end-to-end machine learning classification project predicting passenger survival on the RMS Titanic. The workflow emphasizes clean data preprocessing, leak-free encoding, domain-driven feature engineering, and systematic model evaluation comparing **Decision Tree** and **Random Forest** classifiers.

---

## Project Workflow

1. **Exploratory Data Analysis (EDA) & Data Cleaning**
   - Analyzed survival rates across passenger classes (`Pclass`), gender (`Sex`), and embarkation ports (`Embarked`).
   - Handled missing values (`Age`, `Embarked`, `Fare`) and dropped high-cardinality/sparse identifiers (`Cabin`, `Ticket`, `PassengerId`, `Name`) to prevent overfitting.

2. **Feature Engineering**
   - **`Title`**: Extracted social titles (`Mr`, `Mrs`, `Miss`, `Master`, etc.) from passenger names using Regular Expressions.
   - **`Is_Child`**: Binary indicator flagging passengers under 15 years old (`Age < 15`).
   - **`Family_Size`**: Total family members aboard (`SibSp + Parch + 1`).
   - **`Family_Category`**: Grouped family sizes into non-linear survival tiers (`Alone`, `Small` [2–4], `Large` [5+]).

3. **Data Splitting & Preprocessing**
   - Split data into **70% Train / 15% Validation / 15% Test** using stratified sampling (`random_state=42`).
   - Applied `OneHotEncoder(drop='first', handle_unknown='ignore')` fitted strictly on training data to prevent data leakage.

4. **Model Training, Tuning & Evaluation**
   - Evaluated **Baseline** vs. **Tuned** models on Validation data to eliminate overfitting, then trained final models on `Train + Validation` (85%) for an unbiased evaluation on the unseen `Test` set.

---

## Model Performance Comparison (Unseen Test Set)

| Model | Hyperparameters | Test Accuracy | Precision (Weighted) | Recall (Weighted) | F1 Score (Weighted) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Decision Tree (Final)** | `max_depth=4`, `random_state=42` | 77.61% | 77.47% | 77.61% | 77.52% |
| **Random Forest (Final)** | `n_estimators=300`, `max_depth=9`, `min_samples_split=5`, `random_state=42` | **79.10%** | **78.90%** | **79.10%** | **78.70%** |

### Key Takeaways
- **Overfitting Control:** Unconstrained trees achieved `98.07%` training accuracy but dropped to `77.61%` on validation. Pruning (`max_depth`) closed the generalization gap.
- **Ensemble Advantage:** The tuned **Random Forest** outperformed the single **Decision Tree** on unseen test data (`79.10%` vs. `77.61%`) by aggregating 300 trees and reducing prediction variance.

---

## Repository Structure
Decision_Tree/
├── Code/
│   └── titanic.ipynb          # Main Jupyter Notebook with full analysis & modeling
├── Data/
│   └── Titanic-Dataset.csv    # Raw dataset
├── requirements.txt           # Python dependencies
└── README.md                  # Project documentation