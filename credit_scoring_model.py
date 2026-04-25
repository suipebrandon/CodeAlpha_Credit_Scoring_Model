"""
Credit Scoring Model Training Pipeline
=======================================
A comprehensive machine learning pipeline for training credit scoring models
on the German Credit Dataset.

Features:
- Data loading and exploration
- Feature preprocessing and engineering
- Multiple model training (Logistic Regression, Random Forest, Gradient Boosting)
- Model evaluation and comparison
- Feature importance analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve, f1_score, accuracy_score
)
import joblib
import warnings
warnings.filterwarnings('ignore')


class CreditScoringPipeline:
    """Complete pipeline for training and evaluating credit scoring models."""
    
    def __init__(self, data_path):
        """Initialize the pipeline with data path."""
        self.data_path = data_path
        self.df = None
        self.df_processed = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def load_data(self):
        """Load the credit dataset."""
        print("Loading data...")
        self.df = pd.read_csv(self.data_path, index_col=0)
        print(f"Dataset shape: {self.df.shape}")
        print(f"\nFirst few rows:\n{self.df.head()}")
        print(f"\nData types:\n{self.df.dtypes}")
        print(f"\nMissing values:\n{self.df.isnull().sum()}")
        return self.df
    
    def explore_data(self):
        """Perform exploratory data analysis."""
        print("\n" + "="*60)
        print("DATA EXPLORATION")
        print("="*60)
        
        print(f"\nDataset Statistics:\n{self.df.describe()}")
        
        print("\n\nCategorical Variables Summary:")
        for col in self.df.select_dtypes(include='object').columns:
            print(f"\n{col}:")
            print(self.df[col].value_counts())
    
    def create_target_variable(self):
        """
        Create a binary target variable for credit risk.
        Since we don't have explicit target, we'll engineer one based on:
        - Low savings + high credit amount = high risk
        - High income (Job=1) + good accounts = low risk
        """
        print("\n" + "="*60)
        print("CREATING TARGET VARIABLE")
        print("="*60)
        
        # Risk factors
        high_credit_risk = self.df['Credit amount'] > self.df['Credit amount'].quantile(0.75)
        low_savings = self.df['Saving accounts'].isin(['little', 'NA'])
        young_age = self.df['Age'] < 30
        long_duration = self.df['Duration'] > self.df['Duration'].quantile(0.75)
        
        # Create risk score
        risk_score = (high_credit_risk.astype(int) + 
                      low_savings.astype(int) + 
                      young_age.astype(int) + 
                      long_duration.astype(int))
        
        # Binary target: high risk if risk_score >= 2
        self.df['Risk'] = (risk_score >= 2).astype(int)
        
        print(f"\nTarget Variable Distribution:")
        print(self.df['Risk'].value_counts())
        print(f"\nRisk Ratio: {self.df['Risk'].mean():.2%}")
        
    def preprocess_features(self):
        """Clean and preprocess features."""
        print("\n" + "="*60)
        print("FEATURE PREPROCESSING")
        print("="*60)
        
        self.df_processed = self.df.copy()
        
        # Handle missing values
        print("\nHandling missing values...")
        
        # For categorical missing values, create 'unknown' category
        categorical_cols = ['Saving accounts', 'Checking account']
        for col in categorical_cols:
            self.df_processed[col] = self.df_processed[col].fillna('unknown')
        
        # Drop the index column if it exists
        if self.df_processed.columns[0] == 'Unnamed: 0':
            self.df_processed = self.df_processed.drop(columns=['Unnamed: 0'])
        
        print("Missing values after imputation:")
        print(self.df_processed.isnull().sum())
        
        return self.df_processed
    
    def engineer_features(self):
        """Create new features for the model."""
        print("\n" + "="*60)
        print("FEATURE ENGINEERING")
        print("="*60)
        
        df = self.df_processed.copy()
        
        # Age groups
        df['Age_Group'] = pd.cut(df['Age'], bins=[0, 30, 40, 50, 100], 
                                 labels=['Young', 'Middle', 'Senior', 'Elderly'])
        
        # Credit-to-income ratio (proxy using credit amount and duration)
        df['Credit_per_Month'] = df['Credit amount'] / df['Duration']
        
        # Financial stability score
        saving_score = {'unknown': 0, 'NA': 0, 'little': 1, 'moderate': 2, 'quite rich': 3, 'rich': 4}
        checking_score = {'unknown': 0, 'NA': 0, 'little': 1, 'moderate': 2, 'quite rich': 3, 'rich': 4}
        
        df['Saving_Score'] = df['Saving accounts'].map(saving_score)
        df['Checking_Score'] = df['Checking account'].map(checking_score)
        df['Financial_Stability'] = df['Saving_Score'] + df['Checking_Score']
        
        # Employment stability (Job level as proxy)
        df['Job_Level'] = df['Job']
        
        # Housing stability
        housing_score = {'rent': 1, 'free': 2, 'own': 3}
        df['Housing_Score'] = df['Housing'].map(housing_score)
        
        print("\nNew features created:")
        print("- Age_Group: Categorical age grouping")
        print("- Credit_per_Month: Monthly credit payment proxy")
        print("- Financial_Stability: Combined savings + checking account score")
        print("- Housing_Score: Housing type encoded as stability indicator")
        
        self.df_processed = df
        return df
    
    def prepare_training_data(self):
        """Prepare features and target for model training."""
        print("\n" + "="*60)
        print("PREPARING TRAINING DATA")
        print("="*60)
        
        df = self.df_processed.copy()
        
        # Separate features and target
        X = df.drop(columns=['Risk', 'Age_Group', 'Saving_Score', 'Checking_Score'])
        y = df['Risk']
        
        # Encode categorical variables
        print("\nEncoding categorical variables...")
        categorical_cols = ['Sex', 'Housing', 'Saving accounts', 'Checking account', 'Purpose']
        
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            self.label_encoders[col] = le
            print(f"  {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.X_train = pd.DataFrame(X_train_scaled, columns=X_train.columns)
        self.X_test = pd.DataFrame(X_test_scaled, columns=X_test.columns)
        self.y_train = y_train.reset_index(drop=True)
        self.y_test = y_test.reset_index(drop=True)
        
        print(f"\nTrain set size: {self.X_train.shape}")
        print(f"Test set size: {self.X_test.shape}")
        print(f"Train set class distribution:\n{self.y_train.value_counts()}")
        
    def train_logistic_regression(self):
        """Train logistic regression model."""
        print("\n" + "="*60)
        print("TRAINING: LOGISTIC REGRESSION")
        print("="*60)
        
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(self.X_train, self.y_train)
        
        # Predictions
        y_pred = model.predict(self.X_test)
        y_pred_proba = model.predict_proba(self.X_test)[:, 1]
        
        # Evaluation
        accuracy = accuracy_score(self.y_test, y_pred)
        roc_auc = roc_auc_score(self.y_test, y_pred_proba)
        
        print(f"\nAccuracy: {accuracy:.4f}")
        print(f"ROC-AUC: {roc_auc:.4f}")
        print(f"\nClassification Report:")
        print(classification_report(self.y_test, y_pred))
        
        self.models['Logistic Regression'] = {
            'model': model,
            'accuracy': accuracy,
            'roc_auc': roc_auc,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
    
    def train_random_forest(self):
        """Train random forest model."""
        print("\n" + "="*60)
        print("TRAINING: RANDOM FOREST")
        print("="*60)
        
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        model.fit(self.X_train, self.y_train)
        
        # Predictions
        y_pred = model.predict(self.X_test)
        y_pred_proba = model.predict_proba(self.X_test)[:, 1]
        
        # Evaluation
        accuracy = accuracy_score(self.y_test, y_pred)
        roc_auc = roc_auc_score(self.y_test, y_pred_proba)
        
        print(f"\nAccuracy: {accuracy:.4f}")
        print(f"ROC-AUC: {roc_auc:.4f}")
        print(f"\nClassification Report:")
        print(classification_report(self.y_test, y_pred))
        
        self.models['Random Forest'] = {
            'model': model,
            'accuracy': accuracy,
            'roc_auc': roc_auc,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
    
    def train_gradient_boosting(self):
        """Train gradient boosting model."""
        print("\n" + "="*60)
        print("TRAINING: GRADIENT BOOSTING")
        print("="*60)
        
        model = GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
        model.fit(self.X_train, self.y_train)
        
        # Predictions
        y_pred = model.predict(self.X_test)
        y_pred_proba = model.predict_proba(self.X_test)[:, 1]
        
        # Evaluation
        accuracy = accuracy_score(self.y_test, y_pred)
        roc_auc = roc_auc_score(self.y_test, y_pred_proba)
        
        print(f"\nAccuracy: {accuracy:.4f}")
        print(f"ROC-AUC: {roc_auc:.4f}")
        print(f"\nClassification Report:")
        print(classification_report(self.y_test, y_pred))
        
        self.models['Gradient Boosting'] = {
            'model': model,
            'accuracy': accuracy,
            'roc_auc': roc_auc,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
    
    def compare_models(self):
        """Compare all trained models."""
        print("\n" + "="*60)
        print("MODEL COMPARISON")
        print("="*60)
        
        results = []
        for name, metrics in self.models.items():
            results.append({
                'Model': name,
                'Accuracy': metrics['accuracy'],
                'ROC-AUC': metrics['roc_auc']
            })
        
        results_df = pd.DataFrame(results)
        print("\n" + results_df.to_string(index=False))
        
        best_model = max(self.models.items(), key=lambda x: x[1]['roc_auc'])
        print(f"\n✓ Best Model: {best_model[0]} (ROC-AUC: {best_model[1]['roc_auc']:.4f})")
        
        return results_df
    
    def plot_roc_curves(self):
        """Plot ROC curves for all models."""
        plt.figure(figsize=(10, 8))
        
        for name, metrics in self.models.items():
            fpr, tpr, _ = roc_curve(self.y_test, metrics['y_pred_proba'])
            roc_auc = metrics['roc_auc']
            plt.plot(fpr, tpr, label=f'{name} (AUC={roc_auc:.3f})', linewidth=2)
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
        plt.legend(loc='lower right', fontsize=11)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('./roc_curves.png', dpi=300, bbox_inches='tight')
        print("\n✓ ROC curves saved to: ./roc_curves.png")
        plt.close()
    
    def plot_feature_importance(self):
        """Plot feature importance for tree-based models."""
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Random Forest
        rf_model = self.models['Random Forest']['model']
        feature_importance_rf = pd.DataFrame({
            'feature': self.X_train.columns,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False).head(15)
        
        axes[0].barh(feature_importance_rf['feature'], feature_importance_rf['importance'], color='steelblue')
        axes[0].set_xlabel('Importance', fontsize=11)
        axes[0].set_title('Random Forest - Feature Importance', fontsize=12, fontweight='bold')
        axes[0].invert_yaxis()
        
        # Gradient Boosting
        gb_model = self.models['Gradient Boosting']['model']
        feature_importance_gb = pd.DataFrame({
            'feature': self.X_train.columns,
            'importance': gb_model.feature_importances_
        }).sort_values('importance', ascending=False).head(15)
        
        axes[1].barh(feature_importance_gb['feature'], feature_importance_gb['importance'], color='darkorange')
        axes[1].set_xlabel('Importance', fontsize=11)
        axes[1].set_title('Gradient Boosting - Feature Importance', fontsize=12, fontweight='bold')
        axes[1].invert_yaxis()
        
        plt.tight_layout()
        plt.savefig('./feature_importance.png', dpi=300, bbox_inches='tight')
        print("✓ Feature importance plot saved to: ./feature_importance.png")
        plt.close()
    
    def save_models(self):
        """Save trained models to disk."""
        print("\n" + "="*60)
        print("SAVING MODELS")
        print("="*60)
        
        for name, metrics in self.models.items():
            model = metrics['model']
            filename = f"./{name.replace(' ', '_').lower()}_model.pkl"
            joblib.dump(model, filename)
            print(f"✓ {name} saved to: {filename}")
        
        # Save scaler
        joblib.dump(self.scaler, './scaler.pkl')
        print("✓ Scaler saved to: ./scaler.pkl")
        
        # Save label encoders
        joblib.dump(self.label_encoders, './label_encoders.pkl')
        print("✓ Label encoders saved to: ./label_encoders.pkl")
    
    def run_full_pipeline(self):
        """Run the complete pipeline."""
        print("\n" + "="*70)
        print(" " * 15 + "CREDIT SCORING MODEL TRAINING PIPELINE")
        print("="*70)
        
        self.load_data()
        self.explore_data()
        self.create_target_variable()
        self.preprocess_features()
        self.engineer_features()
        self.prepare_training_data()
        
        # Train all models
        self.train_logistic_regression()
        self.train_random_forest()
        self.train_gradient_boosting()
        
        # Evaluate and visualize
        results = self.compare_models()
        self.plot_roc_curves()
        self.plot_feature_importance()
        
        # Save models
        self.save_models()
        
        print("\n" + "="*70)
        print("PIPELINE COMPLETE!")
        print("="*70)
        print("\nGenerated Files:")
        print("  - ./logistic_regression_model.pkl")
        print("  - ./random_forest_model.pkl")
        print("  - ./gradient_boosting_model.pkl")
        print("  - ./scaler.pkl")
        print("  - ./label_encoders.pkl")
        print("  - ./roc_curves.png")
        print("  - ./feature_importance.png")
        print("\n")


if __name__ == "__main__":
    pipeline = CreditScoringPipeline('./german_credit_data.csv')
    pipeline.run_full_pipeline()
