"""
Credit Scoring Model Inference
===============================
Script for making predictions on new customers using trained credit scoring models.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder


class CreditScoringInference:
    """Inference class for credit scoring predictions."""
    
    def __init__(self, model_type='random_forest'):
        """
        Initialize inference with a trained model.
        
        Parameters:
        -----------
        model_type : str
            Type of model to use: 'logistic_regression', 'random_forest', or 'gradient_boosting'
        """
        self.model_type = model_type
        self.model = joblib.load(f'/home/claude/{model_type}_model.pkl')
        self.scaler = joblib.load('/home/claude/scaler.pkl')
        self.label_encoders = joblib.load('/home/claude/label_encoders.pkl')
        
    def preprocess_customer_data(self, customer_data):
        """
        Preprocess a single customer record for prediction.
        
        Parameters:
        -----------
        customer_data : dict
            Dictionary containing customer features
            
        Returns:
        --------
        pandas.DataFrame : Preprocessed and scaled features
        """
        df = pd.DataFrame([customer_data])
        
        # Feature engineering
        df['Credit_per_Month'] = df['Credit amount'] / df['Duration']
        
        # Scoring
        saving_score = {'NA': 0, 'little': 1, 'moderate': 2, 'quite rich': 3, 'rich': 4}
        checking_score = {'NA': 0, 'little': 1, 'moderate': 2, 'quite rich': 3, 'rich': 4}
        
        df['Saving_Score'] = df['Saving accounts'].map(saving_score)
        df['Checking_Score'] = df['Checking account'].map(checking_score)
        df['Financial_Stability'] = df['Saving_Score'] + df['Checking_Score']
        
        housing_score = {'rent': 1, 'free': 2, 'own': 3}
        df['Housing_Score'] = df['Housing'].map(housing_score)
        
        # Encode categorical variables
        X = df.copy()
        categorical_cols = ['Sex', 'Housing', 'Saving accounts', 'Checking account', 'Purpose']
        
        for col in categorical_cols:
            if col in self.label_encoders:
                X[col] = self.label_encoders[col].transform(X[col].astype(str))
        
        # Drop engineered columns that won't be in the model input
        X = X.drop(columns=['Saving_Score', 'Checking_Score'], errors='ignore')
        
        # Select features that were in the training set
        feature_order = ['Age', 'Sex', 'Job', 'Housing', 'Saving accounts', 
                        'Checking account', 'Credit amount', 'Duration', 'Purpose',
                        'Credit_per_Month', 'Financial_Stability', 'Housing_Score']
        
        X = X[feature_order]
        
        # Scale features
        X_scaled = self.scaler.transform(X)
        
        return pd.DataFrame(X_scaled, columns=feature_order)
    
    def predict(self, customer_data):
        """
        Make a credit risk prediction for a customer.
        
        Parameters:
        -----------
        customer_data : dict
            Dictionary containing customer features
            
        Returns:
        --------
        dict : Prediction results including risk class and probability
        """
        X = self.preprocess_customer_data(customer_data)
        
        # Get predictions
        prediction = self.model.predict(X)[0]
        probability = self.model.predict_proba(X)[0]
        
        risk_class = 'High Risk' if prediction == 1 else 'Low Risk'
        risk_probability = probability[1]
        
        return {
            'risk_class': risk_class,
            'risk_probability': risk_probability,
            'low_risk_probability': probability[0],
            'recommendation': 'Approve with caution' if risk_probability > 0.5 else 'Approve'
        }
    
    def batch_predict(self, customers_data):
        """
        Make predictions for multiple customers.
        
        Parameters:
        -----------
        customers_data : list of dict
            List of customer records
            
        Returns:
        --------
        pandas.DataFrame : Predictions for all customers
        """
        predictions = []
        
        for i, customer in enumerate(customers_data):
            result = self.predict(customer)
            result['customer_id'] = i
            predictions.append(result)
        
        return pd.DataFrame(predictions)


# Example usage
if __name__ == "__main__":
    print("="*70)
    print("CREDIT SCORING MODEL - INFERENCE EXAMPLE")
    print("="*70)
    
    # Initialize inference with best model
    scorer = CreditScoringInference(model_type='random_forest')
    
    # Example customer 1: Good credit profile
    customer1 = {
        'Age': 35,
        'Sex': 'male',
        'Job': 1,
        'Housing': 'own',
        'Saving accounts': 'quite rich',
        'Checking account': 'moderate',
        'Credit amount': 3000,
        'Duration': 12,
        'Purpose': 'car'
    }
    
    print("\n" + "-"*70)
    print("CUSTOMER 1: Good Credit Profile")
    print("-"*70)
    print(f"Age: {customer1['Age']}")
    print(f"Sex: {customer1['Sex']}")
    print(f"Job Level: {customer1['Job']}")
    print(f"Housing: {customer1['Housing']}")
    print(f"Savings: {customer1['Saving accounts']}")
    print(f"Checking: {customer1['Checking account']}")
    print(f"Credit Amount: ${customer1['Credit amount']:,}")
    print(f"Duration: {customer1['Duration']} months")
    print(f"Purpose: {customer1['Purpose']}")
    
    result1 = scorer.predict(customer1)
    print(f"\n✓ PREDICTION RESULTS:")
    print(f"  Risk Class: {result1['risk_class']}")
    print(f"  Risk Probability: {result1['risk_probability']:.2%}")
    print(f"  Recommendation: {result1['recommendation']}")
    
    # Example customer 2: Higher risk profile
    customer2 = {
        'Age': 22,
        'Sex': 'female',
        'Job': 3,
        'Housing': 'rent',
        'Saving accounts': 'little',
        'Checking account': 'NA',
        'Credit amount': 10000,
        'Duration': 48,
        'Purpose': 'business'
    }
    
    print("\n" + "-"*70)
    print("CUSTOMER 2: Higher Risk Profile")
    print("-"*70)
    print(f"Age: {customer2['Age']}")
    print(f"Sex: {customer2['Sex']}")
    print(f"Job Level: {customer2['Job']}")
    print(f"Housing: {customer2['Housing']}")
    print(f"Savings: {customer2['Saving accounts']}")
    print(f"Checking: {customer2['Checking account']}")
    print(f"Credit Amount: ${customer2['Credit amount']:,}")
    print(f"Duration: {customer2['Duration']} months")
    print(f"Purpose: {customer2['Purpose']}")
    
    result2 = scorer.predict(customer2)
    print(f"\n✓ PREDICTION RESULTS:")
    print(f"  Risk Class: {result2['risk_class']}")
    print(f"  Risk Probability: {result2['risk_probability']:.2%}")
    print(f"  Recommendation: {result2['recommendation']}")
    
    # Example batch prediction
    print("\n" + "-"*70)
    print("BATCH PREDICTION EXAMPLE")
    print("-"*70)
    
    batch_customers = [customer1, customer2]
    batch_results = scorer.batch_predict(batch_customers)
    
    print("\n" + batch_results.to_string(index=False))
    
    print("\n" + "="*70)
