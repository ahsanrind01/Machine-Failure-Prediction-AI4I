# Machine Failure Prediction (AI4I 2020)

Machine Learning Fundamentals — Lab Terminal Project.

Predicts whether an industrial machine will fail (`1`) or operate normally (`0`) from sensor readings (air temperature, process temperature, rotational speed, torque, tool wear, and machine type) using the **AI4I 2020 Predictive Maintenance** dataset.

## Dataset
- **Source:** [AI4I 2020 Predictive Maintenance Dataset (UCI)](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- **Size:** 10,000 rows, 14 raw columns, 0 missing values
- **Class imbalance:** 339 failures (`3.39%`) vs. 9,661 normal (`96.61%`)

## Project Files
- `Machine_Failure_Prediction_AI4I.ipynb` — Complete end-to-end analysis, preprocessing, training, evaluation, cross-validation, feature importance, `class_weight='balanced'` experiment, and prediction helper.
- `ai4i2020.csv` — Raw AI4I 2020 dataset.
- `ai4i_preprocessed.csv` — Cleaned dataset (no `UID`/`UDI`, `Product ID`, or failure-mode leakage columns; `Type` one-hot encoded).

## Methodology
1. **Preprocessing:** Drop identifier columns (`UDI`, `UID`, `Product ID`) and post-failure leakage columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`), verify missing/duplicate rows (`0`), one-hot encode `Type` (`Type_L`, `Type_M`), split 80/20 stratified (`8000` train / `2000` test), and fit `StandardScaler` on training data only.
2. **Models Trained (same split):** Logistic Regression, KNN (`k=5`), Decision Tree (`max_depth=5`), Random Forest (`n_estimators=100`), and Gradient Boosting.
3. **Evaluation Metrics:** Accuracy, Precision, Recall, F1-score, PR-AUC (primary metric for imbalanced data), ROC-AUC, confusion matrices, and classification reports.
4. **Extra Checks:** 5-fold stratified cross-validation, Random Forest feature importance, and `class_weight='balanced'` comparison.

## Key Results (Test Set, 2,000 rows / 68 failures)
- **Best model by PR-AUC:** **Gradient Boosting**
  - Accuracy: `0.986` (vs. `0.966` majority-class baseline)
  - Precision: `0.885`
  - Recall: `0.676`
  - F1-score: `0.767`
  - PR-AUC: `0.802`
  - ROC-AUC: `0.970`
- **Top 3 features (Random Forest importance):** `Torque` (`0.326`), `Rotational speed` (`0.227`), `Tool wear` (`0.170`).

## How to Run
1. Open `Machine_Failure_Prediction_AI4I.ipynb` in Jupyter or VS Code (Python 3.13 with `numpy`, `pandas`, `matplotlib`, and `scikit-learn`).
2. Click **Run All**. The notebook loads the local `ai4i2020.csv` automatically (or falls back to UCI/`ucimlrepo` if removed).
