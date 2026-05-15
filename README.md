# Project 6 — Medical Insurance Charges Prediction

## Overview

This project builds and compares regression models to predict individual medical insurance charges based on patient demographics and lifestyle factors. The dataset contains 1,338 records with features including age, BMI, number of children, smoking status, sex, and region.

The primary goal is to identify the key drivers of insurance costs and evaluate how well different regression algorithms can predict charges from these features.

---

## Dataset

**Source:** [Medical Cost Personal Dataset — Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance)

| Feature | Type | Description |
|---|---|---|
| `age` | Numerical | Age of the primary beneficiary |
| `sex` | Categorical | Insurance contractor sex (male/female) |
| `bmi` | Numerical | Body mass index |
| `children` | Numerical | Number of dependents covered |
| `smoker` | Categorical | Whether the beneficiary smokes (yes/no) |
| `region` | Categorical | Residential region in the US |
| `charges` | Numerical (target) | Individual medical costs billed by insurance |

---

## Project Structure

```
project6_medical_insurance_regression/
│
├── data/
│   └── insurance.csv
├── images/
|   ├── evaluation.png
|   ├── featureimportance.png
|   ├── histograms.png
|   └── plots.png
├── notebook.ipynb
├── requirements.txt
└── README.md
```
## Visualizations
### Evaluation
![Evaluation](images/evaluation.png)

### Feature importances
![Feature importances](images/featureimportance.png)

### Histograms
![Histograms](images/histograms.png)

### Plots
![Plots](images/plots.png)

---

## Workflow

### 1. Exploratory Data Analysis
- Inspected dataset shape, data types, and descriptive statistics
- Identified that `charges` is heavily right-skewed — a log transformation was applied to normalize the distribution
- Visualized relationships between all features and charges using scatter plots (numerical) and boxplots (categorical)
- Key finding: **smoking status** creates a stark separation in charges, far exceeding the influence of any other feature

### 2. Feature Engineering
- Created an interaction term `bmi_smoker = bmi × smoker_yes` to capture the compounded health risk of obesity combined with smoking
- Tested three feature sets: original features, original + interaction, and interaction replacing BMI

### 3. Preprocessing
- Encoded categorical variables using `pd.get_dummies` with `drop_first=True` to avoid multicollinearity
- Applied log transformation to the target variable (`log_charges`)
- Performed an 80/20 train/test split with `random_state=42`
- Applied `StandardScaler` to features for linear models (Random Forest does not require scaling)

### 4. Model Training & Evaluation
Four models were trained and evaluated:

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression | ~$5,800 | ~$3,900 | ~0.790 |
| Ridge Regression | ~$5,800 | ~$3,900 | ~0.790 |
| Lasso Regression | ~$5,900 | ~$3,950 | ~0.787 |
| **Random Forest** | **~$4,300** | **~$2,086** | **0.877** |

> Metrics are computed in original dollar scale after back-transforming predictions with `np.exp()`.

### 5. Model Diagnostics
- **Predicted vs Actual plot:** Random Forest predictions cluster tightly around the perfect-prediction line, with some spread at high charge values
- **Residual plot:** Residuals are roughly centered at zero with no strong systematic pattern, indicating a well-calibrated model
- **Feature Importance:** `smoker_yes` dominates all other features, confirming the EDA intuition. `age` and `bmi` rank as secondary predictors

---

## Key Findings

1. **Smoking status is the single most powerful predictor** of insurance charges, contributing more than all other features combined according to Random Forest feature importances.
2. **Random Forest outperforms all linear models** significantly (R² = 0.877 vs ~0.790), suggesting non-linear interactions between features that linear models cannot capture.
3. **Ridge and Lasso perform similarly to plain Linear Regression** on this dataset, indicating that multicollinearity and feature redundancy are not major issues in the original feature set.
4. **The BMI × smoker interaction term** did not significantly improve model performance beyond what the Random Forest already captured implicitly through its splitting mechanism.
5. **Log-transforming the target variable** was essential — models trained on raw charges produce poorly distributed residuals due to the heavy right skew.

---

## Concepts Demonstrated

- Target variable transformation (log-transform for skewed distributions)
- Regression metrics: RMSE, MAE, R²
- Ridge and Lasso regularization and when they help
- Why linear models require feature scaling but tree-based models do not
- Feature engineering with interaction terms
- Residual plot interpretation
- Feature importance extraction from ensemble models

---

## Tools & Libraries

- Python 3.x
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn

---

## Author

**Meschac Colongo**
M.Sc. Bioengineering Candidate — Cyprus International University
[GitHub: github.com/Mesolongo](https://github.com/Mesolongo)
