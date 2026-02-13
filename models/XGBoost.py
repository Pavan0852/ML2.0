from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
try:
	from xgboost import XGBClassifier
except Exception:
	XGBClassifier = None
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
							 f1_score, roc_auc_score, confusion_matrix,
							 classification_report, roc_curve, matthews_corrcoef)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


class XGBoostModel:
	def __init__(self, n_estimators=100, random_state=42):
		self.n_estimators = n_estimators
		self.random_state = random_state
		self.model = None
		self.scaler = None
		self.X_train = None
		self.X_test = None
		self.y_train = None
		self.y_test = None
		self.y_pred = None
		self.y_pred_proba = None
		self.metrics = {}

	def load_data(self, filepath):
		df = pd.read_csv(filepath, header=[0, 1], index_col=0)
		df.columns = df.columns.droplevel(0)
		print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
		return df

	def preprocess_data(self, df, target_column='default payment next month'):
		df = df.fillna(df.mean(numeric_only=True))
		y = df[target_column]
		X = df.drop(target_column, axis=1)
		categorical_cols = X.select_dtypes(include=['object']).columns
		if len(categorical_cols) > 0:
			X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
		print(f"Preprocessed data: Features shape {X.shape}")
		print(f"Target distribution:\n{y.value_counts()}")
		return X, y

	def split_data(self, X, y, test_size=0.2):
		self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
			X, y, test_size=test_size, random_state=self.random_state, stratify=y
		)
		print(f"Train set: {self.X_train.shape[0]} samples")
		print(f"Test set: {self.X_test.shape[0]} samples")

	def scale_features(self):
		self.scaler = StandardScaler()
		self.X_train = self.scaler.fit_transform(self.X_train)
		self.X_test = self.scaler.transform(self.X_test)
		print("Features scaled using StandardScaler")

	def train_model(self):
		if XGBClassifier is None:
			raise ImportError("xgboost is not installed. Install it to use XGBClassifier.")
		self.model = XGBClassifier(
			n_estimators=self.n_estimators, random_state=self.random_state, use_label_encoder=False, eval_metric='logloss'
		)
		self.model.fit(self.X_train, self.y_train)
		print("XGBoost model trained successfully")

	def make_predictions(self):
		self.y_pred = self.model.predict(self.X_test)
		try:
			self.y_pred_proba = self.model.predict_proba(self.X_test)[:, 1]
		except Exception:
			self.y_pred_proba = None
		print("Predictions made on test set")

	def evaluate_model(self):
		roc_auc = roc_auc_score(self.y_test, self.y_pred_proba) if self.y_pred_proba is not None else np.nan
		self.metrics = {
			'accuracy': accuracy_score(self.y_test, self.y_pred),
			'precision': precision_score(self.y_test, self.y_pred),
			'recall': recall_score(self.y_test, self.y_pred),
			'f1_score': f1_score(self.y_test, self.y_pred),
			'roc_auc': roc_auc,
			'mcc': matthews_corrcoef(self.y_test, self.y_pred)
		}
		print("\n" + "="*50)
		print("XGBOOST - MODEL EVALUATION METRICS")
		print("="*50)
		print(f"Accuracy:  {self.metrics['accuracy']:.4f}")
		print(f"Precision: {self.metrics['precision']:.4f}")
		print(f"Recall:    {self.metrics['recall']:.4f}")
		print(f"F1-Score:  {self.metrics['f1_score']:.4f}")
		print(f"ROC-AUC:   {self.metrics['roc_auc']:.4f}")
		print(f"MCC:       {self.metrics['mcc']:.4f}")
		print("="*50)
		print("\nClassification Report:")
		print(classification_report(self.y_test, self.y_pred))
		cm = confusion_matrix(self.y_test, self.y_pred)
		print(f"Confusion Matrix:\n{cm}")
		return self.metrics

	def cross_validate(self, X, y, cv=5):
		cv_scores = cross_val_score(self.model, X, y, cv=cv, scoring='accuracy')
		print(f"\nCross-Validation Scores: {cv_scores}")
		print(f"Mean CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

	def run_pipeline(self, filepath, target_column='default payment next month'):
		print("\n" + "="*50)
		print("XGBOOST - PIPELINE EXECUTION")
		print("="*50)
		df = self.load_data(filepath)
		X, y = self.preprocess_data(df, target_column)
		self.split_data(X, y)
		self.scale_features()
		self.train_model()
		self.make_predictions()
		self.evaluate_model()
		self.cross_validate(self.X_train, self.y_train, cv=5)
		return self.metrics


if __name__ == "__main__":
	model = XGBoostModel(n_estimators=100)
	data_path = Path(__file__).resolve().parents[1] / "data" / "credit_card.csv"
	model.run_pipeline(str(data_path))
