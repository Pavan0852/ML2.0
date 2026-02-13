# Credit Card Default Payment Prediction — ML Assignment 2.0

## Overview

This repository implements **six machine learning classification models** to predict credit card default payment status. The project includes standalone model implementations, a unified Streamlit web application, and comprehensive evaluation metrics across multiple performance indicators.

**Target Variable**: `default payment next month` (binary: 1 = default, 0 = no default)  
**Dataset**: Credit card client dataset (30,000 records, 24 features)

---

## Project Structure

```
d:\Machine_Learning\ML_Assignment_2.0\
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── data/
│   ├── credit_card.csv            # Primary dataset (30K rows, multi-line header)
│   └── ML_Assignment_2.pdf        # Assignment specification
└── models/
    ├── logistic.py                # Logistic Regression
    ├── logistic_results.json      # Logistic Regression metrics
    ├── decisiontree.py            # Decision Tree Classifier
    ├── decisiontree_results.json  # Decision Tree metrics
    ├── KNN.py                     # K-Nearest Neighbors
    ├── knn_results.json           # KNN metrics
    ├── naivebayes.py              # Gaussian Naive Bayes
    ├── naivebayes_results.json    # Naive Bayes metrics
    ├── randomforest.py            # Random Forest Classifier
    ├── randomforest_results.json  # Random Forest metrics
    ├── XGBoost.py                 # XGBoost Classifier
    └── XGBoost_results.json       # XGBoost metrics
```

---

## Installation

### Prerequisites
- Python 3.8+
- Windows/Linux/macOS

### Step 1: Create Virtual Environment

```bash
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# Windows (Command Prompt)
python -m venv .venv
.venv\Scripts\activate.bat

# Linux/macOS
python3 -m venv .venv
source .venv/bin/activate
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

For offline or alternative installation:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn streamlit xgboost
```

---

## Usage

### Option 1: Streamlit Web Interface (Recommended)

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501` in your browser.

**Features**:
- Upload custom CSV or use default dataset
- Select model (Logistic, Decision Tree, KNN, Naive Bayes, Random Forest, XGBoost)
- Adjust hyperparameters (n_neighbors, n_estimators, max_depth, test_size)
- View evaluation metrics in real-time
- Display confusion matrix and classification report
- Auto-save metrics to JSON

### Option 2: Console Fallback

```bash
python app.py
```

Runs Logistic Regression on the default dataset and prints metrics to console (no Streamlit required).

### Option 3: Run Individual Models

```bash
python models/logistic.py
python models/randomforest.py
python models/XGBoost.py
# ... etc
```

Each model saves metrics to `models/{model_name}_results.json` automatically.

---

## Models Implemented

| Model | File | Algorithm | Key Hyperparameters |
|-------|------|-----------|-------------------|
| **Logistic Regression** | `logistic.py` | Linear classifier (sigmoid) | max_iter=1000 |
| **Decision Tree** | `decisiontree.py` | CART algorithm | max_depth=None |
| **K-Nearest Neighbors** | `KNN.py` | Instance-based learning | n_neighbors=5 |
| **Naive Bayes** | `naivebayes.py` | Gaussian probabilistic | (no key params) |
| **Random Forest** | `randomforest.py` | Ensemble (bagging) | n_estimators=100 |
| **XGBoost** | `XGBoost.py` | Gradient boosting | n_estimators=100 |

---

## Evaluation Metrics

All models are evaluated on the same test set (80/20 train-test split, stratified) using six metrics:

1. **Accuracy** — Overall correctness (TP+TN)/(TP+TN+FP+FN)
2. **Precision** — Of predicted defaults, how many are correct TP/(TP+FP)
3. **Recall** — Of actual defaults, how many we caught TP/(TP+FN)
4. **F1-Score** — Harmonic mean of precision & recall
5. **AUC (ROC-AUC)** — Area under receiver operating characteristic curve
6. **MCC** — Matthews Correlation Coefficient (balanced measure for imbalanced data)

### Baseline Results (from `models/*_results.json`)

```json
{
  "Logistic": { "accuracy": 0.8077, "auc": 0.7076, "precision": 0.6868, "recall": 0.2396, "f1": 0.3553, "mcc": 0.3244 },
  "DecisionTree": { "accuracy": 0.7152, "auc": 0.6079, "precision": 0.3704, "recall": 0.4115, "f1": 0.3899, "mcc": 0.2052 },
  "KNN": { "accuracy": 0.7928, "auc": 0.7015, "precision": 0.5487, "recall": 0.3564, "f1": 0.4322, "mcc": 0.3233 },
  "NaiveBayes": { "accuracy": 0.7525, "auc": 0.7249, "precision": 0.4515, "recall": 0.5539, "f1": 0.4975, "mcc": 0.3386 },
  "RandomForest": { "accuracy": 0.8117, "auc": 0.7507, "precision": 0.6308, "recall": 0.3580, "f1": 0.4567, "mcc": 0.3739 },
  "XGBoost": { "accuracy": 0.8118, "auc": 0.7565, "precision": 0.6289, "recall": 0.3640, "f1": 0.4611, "mcc": 0.3764 }
}
```

**Best Performers**:
- **Highest Accuracy**: XGBoost (81.18%)
- **Highest AUC**: XGBoost (75.65%)
- **Highest MCC**: XGBoost (0.3764)

---

## Data Preprocessing

1. **Header Detection** — Automatically detects 2-line headers and flattens to single-line column names
2. **Missing Values** — Fills numeric NaNs with column means
3. **Categorical Encoding** — One-hot encodes categorical features (drop_first=True)
4. **Feature Scaling** — StandardScaler on numeric features with >2 unique values for fair model comparison
5. **Train-Test Split** — 80/20 stratified split (maintains class distribution)

---

## Features Used

After preprocessing, all 23 features are used (1 target variable excluded):
- **Numeric**: LIMIT_BAL, AGE, BILL_AMT1-6, PAY_AMT1-6, PAY_0, PAY_2-6
- **Categorical**: SEX, EDUCATION, MARRIAGE (one-hot encoded)

---

## Troubleshooting

### Port 8501 already in use?
```bash
streamlit run app.py --server.port 8502
```

### XGBoost import error?
Install manually:
```bash
pip install xgboost
```
Or remove XGBoost from model selection in app.

### Dataset not found?
Ensure `data/credit_card.csv` exists in the project root with the correct structure.

### Type errors during scaling?
Fixed in version — all numeric columns are cast to float before StandardScaler application.

---

## Development & Contribution

To add a new model:
1. Create `models/newmodel.py` with the same class structure
2. Implement: `__init__`, `load_data`, `preprocess_data`, `split_data`, `scale_features`, `train_model`, `make_predictions`, `evaluate_model`, `run_pipeline`
3. Add to `MODEL_MAP` in `app.py`
4. Run and results auto-save to `models/{model_name}_results.json`

---

## References

- **scikit-learn**: https://scikit-learn.org/
- **XGBoost**: https://xgboost.readthedocs.io/
- **Streamlit**: https://streamlit.io/
- **Dataset**: UCI Credit Card Default Dataset

---

## License

This assignment is provided for educational purposes.

---

## Contact & Support

For issues, refer to:
- Check `models/*_results.json` for detailed per-model metrics
- Consult the assignment PDF for original specifications
- Update `requirements.txt` if environment issues arise

