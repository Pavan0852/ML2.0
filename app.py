try:
    import streamlit as st
    _STREAMLIT_AVAILABLE = True
except Exception:
    _STREAMLIT_AVAILABLE = False

    class _ConsoleSt:
        def title(self, *args, **kwargs):
            print(*args)

        def write(self, *args, **kwargs):
            print(*args)

        def button(self, label):
            resp = input(f"{label} [y/N]: ").strip().lower()
            return resp in ("y", "yes")

        def checkbox(self, label, value=False):
            resp = input(f"{label} [y/N]: ").strip().lower()
            return resp in ("y", "yes")

    st = _ConsoleSt()


import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score,
                             confusion_matrix, classification_report)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None


DATA_DEFAULT = Path(__file__).resolve().parents[0] / "data" / "credit_card.csv"
TARGET_DEFAULT = 'default payment next month'


def load_dataframe(uploaded_file):
    # Read first two rows to detect 2-line header used in this dataset
    # Support both file path (None -> DATA_DEFAULT) and uploaded file-like objects
    source_path = None
    content_bytes = None
    if uploaded_file is None:
        source_path = str(DATA_DEFAULT)
    else:
        # Streamlit's UploadedFile supports getvalue()
        try:
            content_bytes = uploaded_file.getvalue()
        except Exception:
            # fallback: try reading pointer
            uploaded_file.seek(0)
            content_bytes = uploaded_file.read()

    # Read preview
    try:
        if content_bytes is None:
            preview = pd.read_csv(source_path, header=None, nrows=2)
        else:
            preview = pd.read_csv(io.BytesIO(content_bytes), header=None, nrows=2)
    except Exception:
        # Fallback to full read
        if content_bytes is None:
            df = pd.read_csv(source_path)
        else:
            df = pd.read_csv(io.BytesIO(content_bytes))
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(0)
        return df

    # Heuristic: if first preview row contains tokens like X1,X2 and second row contains 'LIMIT_BAL' (dataset-specific), treat as two-line header
    first_row = preview.iloc[0].astype(str).tolist()
    second_row = preview.iloc[1].astype(str).tolist()
    two_line_header = False
    try:
        if any(str(s).strip().startswith('X') for s in first_row if str(s) not in ('nan', '')) and ('LIMIT_BAL' in second_row or TARGET_DEFAULT.replace(' ', '').lower() in ''.join(second_row).replace(' ', '').lower()):
            two_line_header = True
    except Exception:
        two_line_header = False

    # Read full dataframe accordingly
    if two_line_header:
        if content_bytes is None:
            df = pd.read_csv(source_path, header=[0, 1], index_col=0)
        else:
            df = pd.read_csv(io.BytesIO(content_bytes), header=[0, 1], index_col=0)
        # flatten multiindex
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.droplevel(0)
    else:
        if content_bytes is None:
            df = pd.read_csv(source_path)
        else:
            df = pd.read_csv(io.BytesIO(content_bytes))

    return df


def preprocess(df, target_col=TARGET_DEFAULT):
    df = df.copy()
    # If target not present try to find close match
    if target_col not in df.columns:
        # try stripping whitespace variants
        candidates = [c for c in df.columns if target_col.replace(' ', '').lower() in c.replace(' ', '').lower()]
        if candidates:
            target_col = candidates[0]

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset")

    # Ensure numeric target (map yes/no if needed)
    if df[target_col].dtype == object:
        df[target_col] = df[target_col].map({'yes': 1, 'no': 0}).fillna(df[target_col])

    # Fill missing numeric values
    df = df.fillna(df.mean(numeric_only=True))

    # One-hot encode categoricals
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    if target_col in cat_cols:
        cat_cols.remove(target_col)
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


def scale_numeric(X_train, X_test):
    scaler = StandardScaler()
    # Ensure we operate on DataFrames
    if not hasattr(X_train, 'columns'):
        X_train = pd.DataFrame(X_train)
    if not hasattr(X_test, 'columns'):
        X_test = pd.DataFrame(X_test)

    numeric_like = [c for c in X_train.columns if X_train[c].nunique() > 2]
    if numeric_like:
        # convert to float to allow assigning scaled float values into dataframe
        X_train[numeric_like] = X_train[numeric_like].astype(float)
        X_test[numeric_like] = X_test[numeric_like].astype(float)
        scaler.fit(X_train[numeric_like])
        X_train.loc[:, numeric_like] = scaler.transform(X_train[numeric_like])
        X_test.loc[:, numeric_like] = scaler.transform(X_test[numeric_like])
    return X_train, X_test


def train_model(model_name, X_train, y_train, params):
    if model_name == 'Logistic Regression':
        model = LogisticRegression(max_iter=1000, random_state=42)
    elif model_name == 'Decision Tree':
        model = DecisionTreeClassifier(max_depth=params.get('max_depth', None), random_state=42)
    elif model_name == 'KNN':
        model = KNeighborsClassifier(n_neighbors=params.get('n_neighbors', 5))
    elif model_name == 'Naive Bayes':
        model = GaussianNB()
    elif model_name == 'Random Forest':
        model = RandomForestClassifier(n_estimators=params.get('n_estimators', 100), random_state=42, n_jobs=-1)
    elif model_name == 'XGBoost':
        if XGBClassifier is None:
            raise RuntimeError('xgboost is not available in the environment')
        model = XGBClassifier(n_estimators=params.get('n_estimators', 100), use_label_encoder=False, eval_metric='logloss', random_state=42)
    else:
        raise ValueError('Unknown model')

    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    try:
        y_prob = model.predict_proba(X_test)[:, 1]
    except Exception:
        y_prob = None

    metrics = {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'precision': float(precision_score(y_test, y_pred, zero_division=0)),
        'recall': float(recall_score(y_test, y_pred, zero_division=0)),
        'f1': float(f1_score(y_test, y_pred, zero_division=0)),
        'mcc': float(matthews_corrcoef(y_test, y_pred)),
    }
    if y_prob is not None:
        try:
            metrics['auc'] = float(roc_auc_score(y_test, y_prob))
        except Exception:
            metrics['auc'] = None
    else:
        metrics['auc'] = None

    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0, output_dict=True)
    return metrics, cm, report


def save_metrics(model_name, metrics):
    # Naming convention: models/{lowercase_model_name}_results.json
    model_name_map = {
        'Logistic Regression': 'logistic_results.json',
        'Decision Tree': 'decisiontree_results.json',
        'KNN': 'knn_results.json',
        'Naive Bayes': 'naivebayes_results.json',
        'Random Forest': 'randomforest_results.json',
        'XGBoost': 'XGBoost_results.json'
    }
    
    out_dir = Path(__file__).resolve().parent / 'models'
    out_dir.mkdir(exist_ok=True)
    
    # Get the filename from the map, or fallback to lowercase convention
    filename = model_name_map.get(model_name, f"{model_name.lower().replace(' ', '')}_results.json")
    fname = out_dir / filename
    
    with open(fname, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    return fname


def run_app():
    st.title('Credit Card Default — Model Playground')
    st.write('Upload a CSV or use the default `data/credit_card.csv`.')

    uploaded_file = st.file_uploader('Upload CSV', type=['csv'])
    use_default = st.checkbox('Use default dataset', value=(uploaded_file is None))

    col1, col2 = st.columns(2)
    with col1:
        model_name = st.selectbox('Select model', ['Logistic Regression', 'Decision Tree', 'KNN', 'Naive Bayes', 'Random Forest', 'XGBoost'])
    with col2:
        test_size = st.slider('Test size (%)', 5, 50, 20)

    params = {}
    if model_name == 'KNN':
        params['n_neighbors'] = st.number_input('n_neighbors', value=5, min_value=1)
    if model_name in ('Random Forest', 'XGBoost'):
        params['n_estimators'] = st.number_input('n_estimators', value=100, min_value=10)
    if model_name == 'Decision Tree':
        params['max_depth'] = st.number_input('max_depth (0 for None)', value=0, min_value=0)
        if params['max_depth'] == 0:
            params['max_depth'] = None

    run = st.button('Run')

    if run:
        try:
            df = load_dataframe(uploaded_file if not use_default else None)
        except Exception as e:
            st.error(f'Could not load dataset: {e}')
            return

        try:
            X, y = preprocess(df, target_col=TARGET_DEFAULT)
        except Exception as e:
            st.error(str(e))
            return

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size/100.0, random_state=42, stratify=y)
        X_train, X_test = scale_numeric(X_train, X_test)

        try:
            model = train_model(model_name, X_train, y_train, params)
        except Exception as e:
            st.error(f'Error training model: {e}')
            return

        metrics, cm, report = evaluate_model(model, X_test, y_test)

        # Save metrics
        save_metrics(model_name, metrics)

        st.subheader('Evaluation Metrics')
        st.table(pd.DataFrame([metrics]).T.rename(columns={0: 'value'}))

        st.subheader('Confusion Matrix')
        fig, ax = plt.subplots()
        im = ax.imshow(cm, cmap='Blues')
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        for (i, j), val in np.ndenumerate(cm):
            ax.text(j, i, int(val), ha='center', va='center', color='black')
        st.pyplot(fig)

        st.subheader('Classification Report')
        st.json(report)


if __name__ == '__main__':
    if _STREAMLIT_AVAILABLE:
        run_app()
    else:
        # console fallback: run logistic on default dataset
        print('Streamlit not available — running console fallback')
        print('Loading default dataset...')
        df = pd.read_csv(DATA_DEFAULT)
        X, y = preprocess(df, target_col=TARGET_DEFAULT)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        X_train, X_test = scale_numeric(X_train, X_test)
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)
        metrics, cm, report = evaluate_model(model, X_test, y_test)
        print('Metrics:')
        print(json.dumps(metrics, indent=2))
        print('Confusion matrix:')
        print(cm.tolist())
