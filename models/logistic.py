from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix, 
                             classification_report, roc_curve, matthews_corrcoef)
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


class LogisticRegressionModel:
    """
    Logistic Regression Model for Credit Card Default Prediction
    """
    
    def __init__(self, random_state=42, max_iter=1000):
        """
        Initialize the Logistic Regression Model
        
        Parameters:
        -----------
        random_state : int
            Random state for reproducibility
        max_iter : int
            Maximum number of iterations for solver convergence
        """
        self.random_state = random_state
        self.max_iter = max_iter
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
        """
        Load data from CSV file
        
        Parameters:
        -----------
        filepath : str
            Path to the CSV file
            
        Returns:
        --------
        df : pandas.DataFrame
            Loaded dataframe
        """
        # Read with multi-level header
        df = pd.read_csv(filepath, header=[0, 1], index_col=0)
        # Flatten multi-level columns
        df.columns = df.columns.droplevel(0)
        print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
        print(f"Columns: {df.columns.tolist()}")
        return df
    
    def preprocess_data(self, df, target_column='default payment next month'):
        """
        Preprocess the data
        
        Parameters:
        -----------
        df : pandas.DataFrame
            Input dataframe
        target_column : str
            Name of the target column
            
        Returns:
        --------
        X : pandas.DataFrame
            Features
        y : pandas.Series
            Target variable
        """
        # Handle missing values
        df = df.fillna(df.mean(numeric_only=True))
        
        # Separate features and target
        y = df[target_column]
        X = df.drop(target_column, axis=1)
        
        # Handle categorical columns if any
        categorical_cols = X.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
        
        print(f"Preprocessed data: Features shape {X.shape}")
        print(f"Target distribution:\n{y.value_counts()}")
        
        return X, y
    
    def split_data(self, X, y, test_size=0.2):
        """
        Split data into training and testing sets
        
        Parameters:
        -----------
        X : pandas.DataFrame
            Features
        y : pandas.Series
            Target variable
        test_size : float
            Proportion of test set
        """
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        print(f"Train set: {self.X_train.shape[0]} samples")
        print(f"Test set: {self.X_test.shape[0]} samples")
    
    def scale_features(self):
        """
        Scale features using StandardScaler
        """
        self.scaler = StandardScaler()
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)
        print("Features scaled using StandardScaler")
    
    def train_model(self, C=1.0, solver='lbfgs'):
        """
        Train the Logistic Regression model
        
        Parameters:
        -----------
        C : float
            Inverse of regularization strength
        solver : str
            Algorithm to use in the optimization problem
        """
        self.model = LogisticRegression(
            C=C,
            solver=solver,
            max_iter=self.max_iter,
            random_state=self.random_state,
            n_jobs=-1
        )
        
        self.model.fit(self.X_train, self.y_train)
        print("Logistic Regression model trained successfully")
    
    def make_predictions(self):
        """
        Make predictions on test set
        """
        self.y_pred = self.model.predict(self.X_test)
        self.y_pred_proba = self.model.predict_proba(self.X_test)[:, 1]
        print("Predictions made on test set")
    
    def evaluate_model(self):
        """
        Evaluate the model and calculate metrics
        """
        self.metrics = {
            'accuracy': accuracy_score(self.y_test, self.y_pred),
            'precision': precision_score(self.y_test, self.y_pred),
            'recall': recall_score(self.y_test, self.y_pred),
            'f1_score': f1_score(self.y_test, self.y_pred),
            'roc_auc': roc_auc_score(self.y_test, self.y_pred_proba),
            'mcc': matthews_corrcoef(self.y_test, self.y_pred)
        }
        
        print("\n" + "="*50)
        print("LOGISTIC REGRESSION - MODEL EVALUATION METRICS")
        print("="*50)
        print(f"Accuracy:  {self.metrics['accuracy']:.4f}")
        print(f"Precision: {self.metrics['precision']:.4f}")
        print(f"Recall:    {self.metrics['recall']:.4f}")
        print(f"F1-Score:  {self.metrics['f1_score']:.4f}")
        print(f"ROC-AUC:   {self.metrics['roc_auc']:.4f}")
        print(f"MCC:       {self.metrics['mcc']:.4f}")
        print("="*50)
        
        # Classification Report
        print("\nClassification Report:")
        print(classification_report(self.y_test, self.y_pred))
        
        # Confusion Matrix
        cm = confusion_matrix(self.y_test, self.y_pred)
        print(f"Confusion Matrix:\n{cm}")
        
        return self.metrics
    
    def cross_validate(self, X, y, cv=5):
        """
        Perform cross-validation
        
        Parameters:
        -----------
        X : array-like
            Features
        y : array-like
            Target variable
        cv : int
            Number of folds
        """
        cv_scores = cross_val_score(self.model, X, y, cv=cv, scoring='accuracy')
        print(f"\nCross-Validation Scores: {cv_scores}")
        print(f"Mean CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    def plot_confusion_matrix(self, figsize=(8, 6)):
        """
        Plot confusion matrix
        """
        cm = confusion_matrix(self.y_test, self.y_pred)
        plt.figure(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=['No Default', 'Default'],
                    yticklabels=['No Default', 'Default'])
        plt.title('Logistic Regression - Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('logistic_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_roc_curve(self, figsize=(8, 6)):
        """
        Plot ROC curve
        """
        fpr, tpr, _ = roc_curve(self.y_test, self.y_pred_proba)
        
        plt.figure(figsize=figsize)
        plt.plot(fpr, tpr, 'b-', label=f'ROC Curve (AUC = {self.metrics["roc_auc"]:.4f})')
        plt.plot([0, 1], [0, 1], 'r--', label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Logistic Regression - ROC Curve')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('logistic_roc_curve.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def run_pipeline(self, filepath, target_column='default payment next month'):
        """
        Run the complete machine learning pipeline
        
        Parameters:
        -----------
        filepath : str
            Path to the data file
        target_column : str
            Name of the target column
        """
        print("\n" + "="*50)
        print("LOGISTIC REGRESSION - PIPELINE EXECUTION")
        print("="*50)
        
        # Load data
        df = self.load_data(filepath)
        
        # Preprocess
        X, y = self.preprocess_data(df, target_column)
        
        # Split data
        self.split_data(X, y)
        
        # Scale features
        self.scale_features()
        
        # Train model
        self.train_model()
        
        # Make predictions
        self.make_predictions()
        
        # Evaluate
        self.evaluate_model()
        
        # Cross-validation
        self.cross_validate(self.X_train, self.y_train, cv=5)
        
        return self.metrics


if __name__ == "__main__":
    # Create and run the model
    lr_model = LogisticRegressionModel(random_state=42)
    
    # Build the data path from the current file location
    data_path = Path(__file__).resolve().parents[1] / "data" / "credit_card.csv"
    
    # Run pipeline
    metrics = lr_model.run_pipeline(
        filepath=str(data_path),
        target_column='default payment next month'
    )
