# CredLoan — Loan Approval Prediction

A machine learning project that predicts whether a loan application will be approved or rejected, based on applicant financial and demographic data. The notebook covers the full pipeline: data cleaning, exploratory data analysis, preprocessing, model training with hyperparameter tuning, evaluation, and model export.

## Overview

This project uses a dataset of 1,000 loan applicants to build and compare three classification models — Logistic Regression, Naive Bayes, and K-Nearest Neighbors — to predict the `Loan_Approved` target variable. The best-performing model is selected automatically based on cross-validation score and saved as a reusable artifact.

## Dataset

The dataset (`loan_approval_data.csv`) contains 1,000 records with 19 features prior to preprocessing, including:

- **Applicant_ID** — unique identifier (dropped before modeling)
- **Applicant_Income**, **Coapplicant_Income** — income figures
- **Employment_Status**, **Employer_Category** — employment details
- **Age**, **Marital_Status**, **Dependents**, **Education_Level**, **Gender** — demographic attributes
- **Credit_Score**, **Existing_Loans**, **DTI_Ratio** — credit history indicators
- **Savings**, **Collateral_Value**, **Loan_Amount**, **Loan_Term** — financial details of the loan
- **Loan_Purpose**, **Property_Area** — loan context
- **Loan_Approved** — target variable (`Yes` / `No`)

Several numerical and categorical columns contain missing values, which are handled during preprocessing.

## Workflow

1. **Data Loading & Inspection** — load the CSV, inspect shape, types, and summary statistics.
2. **Handling Missing Data** — numerical columns are imputed with the mean; categorical columns are imputed with the most frequent value, using `SimpleImputer`.
3. **Exploratory Data Analysis** — visualize the loan approval distribution, gender distribution, and education level distribution using Matplotlib and Seaborn.
4. **Preprocessing Pipeline** — a `ColumnTransformer` applies `StandardScaler` to numerical features and `OneHotEncoder` to categorical features.
5. **Train/Test Split** — 80/20 split, stratified on the target variable.
6. **Model Pipelines** — separate `Pipeline` objects combine preprocessing with each classifier:
   - Logistic Regression
   - Gaussian Naive Bayes
   - K-Nearest Neighbors
7. **Hyperparameter Tuning** — `GridSearchCV` (5-fold cross-validation) tunes each model:
   - Logistic Regression: `C` ∈ {0.01, 0.1, 1, 10}
   - Naive Bayes: `var_smoothing` ∈ {1e-9, 1e-8, 1e-7}
   - KNN: `n_neighbors` ∈ {3, 5, 7, 9}, `weights` ∈ {uniform, distance}
8. **Evaluation** — each tuned model is evaluated on the test set with accuracy, classification report, and confusion matrix.
9. **Model Selection** — the model with the highest cross-validation score is chosen as the final model.
10. **Model Export** — the best model (full pipeline, including preprocessing) is saved with `joblib` as `loan_model_best.pkl`.

## Results

| Model | Best Parameters | Test Accuracy |
|---|---|---|
| Logistic Regression | `C = 1` | 0.805 |
| Naive Bayes | `var_smoothing = 1e-9` | 0.815 |
| KNN | (tuned via grid search) | — |

The notebook automatically selects the model with the best cross-validation score; in the run captured here, **Logistic Regression** was selected as the final model, achieving **80.5% accuracy** on the held-out test set, with a recall of 0.77 and precision of 0.65 for the approved (`Yes`) class.

## Tech Stack

- Python 3
- pandas, NumPy
- scikit-learn (`Pipeline`, `ColumnTransformer`, `GridSearchCV`, `LogisticRegression`, `GaussianNB`, `KNeighborsClassifier`)
- Matplotlib, Seaborn
- joblib

## Getting Started

### Prerequisites

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib jupyter
```

### Running the Notebook

1. Clone this repository.
2. Place `loan_approval_data.csv` in the project root (same directory as the notebook).
3. Launch Jupyter and open `CredLoan.ipynb`:

```bash
jupyter notebook CredLoan.ipynb
```

4. Run all cells in order. The final model will be saved as `loan_model_best.pkl`.

### Using the Saved Model

```python
import joblib

model = joblib.load("loan_model_best.pkl")
predictions = model.predict(X_new)  # X_new must have the same raw columns as the training data
```

Since the saved object is the full pipeline (preprocessing + classifier), raw, unscaled, unencoded data can be passed directly.

## Project Structure

```
.
├── CredLoan.ipynb          # Main notebook: EDA, preprocessing, training, evaluation
├── loan_approval_data.csv  # Dataset (not included — add your own)
├── loan_model_best.pkl     # Exported best model (generated after running the notebook)
└── README.md
```

## Possible Improvements

- Add more models (e.g., Random Forest, XGBoost, SVM) for comparison.
- Engineer additional features (e.g., total income, loan-to-income ratio).
- Address class imbalance (loan approval classes are imbalanced) with techniques like SMOTE or class weighting.
- Add SHAP or feature importance analysis for model interpretability.
- Build a simple inference script or API around the saved pipeline.

## License

This project is open source and available for personal or academic use. Add a license of your choice (e.g., MIT) if distributing publicly.
