# Credit Scoring Model - Complete ML Pipeline

A production-ready machine learning solution for credit risk assessment using the German Credit Dataset.

## Table of Contents
1. [Overview](#overview)
2. [Dataset Description](#dataset-description)
3. [Architecture](#architecture)
4. [Features](#features)
5. [Installation](#installation)
6. [Usage](#usage)
7. [Model Performance](#model-performance)
8. [File Descriptions](#file-descriptions)

---

## Overview

This project implements a comprehensive credit scoring system that predicts credit risk for loan applicants. The pipeline includes:

- **Data preprocessing** and missing value handling
- **Feature engineering** with domain-specific indicators
- **Multiple model training** (Logistic Regression, Random Forest, Gradient Boosting)
- **Model evaluation** with ROC-AUC and classification metrics
- **Production inference** for real-time predictions
- **Visualization** of model performance and feature importance

---

## Dataset Description

### German Credit Dataset
- **Records**: 1,000 loan applications
- **Features**: 10 original attributes

### Features:
| Feature | Type | Description |
|---------|------|-------------|
| Age | Integer | Applicant age in years |
| Sex | Categorical | male/female |
| Job | Integer | Job level classification (1-4) |
| Housing | Categorical | Housing status (own, rent, free) |
| Saving accounts | Categorical | Savings level (NA, little, moderate, quite rich, rich) |
| Checking account | Categorical | Checking account status |
| Credit amount | Integer | Requested credit amount in currency units |
| Duration | Integer | Requested credit duration in months |
| Purpose | Categorical | Loan purpose (car, education, business, etc.) |

### Target Variable
**Risk** (Binary Classification)
- **0 = Low Risk**: Likely to repay loan (negative class)
- **1 = High Risk**: Likely to default (positive class)

Target creation logic:
```
Risk Factors:
- High credit amount (>75th percentile)
- Low savings (little or none)
- Young age (<30 years)
- Long duration (>75th percentile)

High Risk = 2+ risk factors present
```

---

## Architecture

```
┌─────────────────────────────────────────┐
│         Raw Credit Data (CSV)           │
└────────────┬────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────┐
│      Data Loading & Exploration         │
│  - Summary statistics                   │
│  - Distribution analysis                │
│  - Missing value detection              │
└────────────┬────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────┐
│         Data Preprocessing              │
│  - Handle missing values                │
│  - Target variable creation             │
│  - Categorical encoding                 │
└────────────┬────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────┐
│       Feature Engineering               │
│  - Age groups (Young, Middle, Senior)   │
│  - Credit per month ratio               │
│  - Financial stability score            │
│  - Housing stability score              │
└────────────┬────────────────────────────┘
             │
             ▼
┌─────────────────────────────────────────┐
│     Train/Test Split (80/20)            │
│  - Stratified sampling                  │
│  - Feature scaling (StandardScaler)     │
└────────────┬────────────────────────────┘
             │
         ┌───┴────┬──────────────┐
         ▼        ▼              ▼
    ┌────────┐ ┌─────────┐ ┌──────────┐
    │Logistic│ │ Random  │ │Gradient  │
    │Regr.  │ │ Forest  │ │ Boosting │
    └─────┬──┘ └────┬────┘ └────┬─────┘
          │         │           │
          └─────────┼───────────┘
                    ▼
         ┌──────────────────────┐
         │  Model Comparison    │
         │  - Accuracy          │
         │  - ROC-AUC           │
         │  - F1-Score          │
         └──────────┬───────────┘
                    ▼
         ┌──────────────────────┐
         │  Best Model Selected │
         │  & Deployed          │
         └──────────────────────┘
```

---

## Features

### Engineered Features:

1. **Age_Group**
   - Categorical binning: Young (≤30), Middle (30-40), Senior (40-50), Elderly (>50)
   - Captures age-related risk patterns

2. **Credit_per_Month**
   - Monthly payment proxy: Credit Amount / Duration
   - Indicates monthly debt burden

3. **Financial_Stability**
   - Combined score from savings + checking accounts
   - Range: 0-8 (0=poorest, 8=richest)

4. **Housing_Score**
   - Numeric encoding of housing status
   - rent=1, free=2, own=3
   - Proxy for financial stability

5. **Saving_Score & Checking_Score**
   - Individual account quality scores
   - NA=0, little=1, moderate=2, quite rich=3, rich=4

---

## Installation

### Requirements:
```
Python 3.7+
pandas >= 1.1.0
numpy >= 1.19.0
scikit-learn >= 0.24.0
matplotlib >= 3.3.0
seaborn >= 0.11.0
joblib >= 1.0.0
```

### Install Dependencies:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

---

## Usage

### 1. Training the Model (Standard)

```bash
python3 credit_scoring_model.py
```

This will run the full pipeline automatically, from data loading to model persistence.

### 2. Training the Model (Interactive)

For a step-by-step experience where you can see the results of each stage and pause between execution steps:

```bash
python3 interactive_training.py
```

### 3. Making Predictions

```python
from credit_scoring_inference import CreditScoringInference

# Initialize scorer with best model
scorer = CreditScoringInference(model_type='random_forest')

# Make prediction for single customer
customer = {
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

result = scorer.predict(customer)
print(f"Risk Class: {result['risk_class']}")
print(f"Risk Probability: {result['risk_probability']:.2%}")
print(f"Recommendation: {result['recommendation']}")
```

---

## File Descriptions

### Core Logic
*   **`credit_scoring_model.py`**: The primary machine learning pipeline. Contains the `CreditScoringPipeline` class with methods for data loading, preprocessing, feature engineering, model training (3 algorithms), and evaluation.
*   **`credit_scoring_inference.py`**: Production-ready inference script for making single or batch predictions using trained models.
*   **`interactive_training.py`**: A CLI-based interactive wrapper that allows running the training pipeline step-by-step with informative pauses and status updates.

### Data & Artifacts
*   **`german_credit_data.csv`**: The raw dataset used for training and evaluation.
*   **`*.pkl`**: Trained model files (Logistic Regression, Random Forest, Gradient Boosting) and preprocessing artifacts (Scaler, Label Encoders).
*   **`*.png`**: Evaluation plots including ROC curves and feature importance charts.

### Configuration
*   **`.gitignore`**: Prepared git configuration to exclude unnecessary files and caches.
*   **`requirements.txt`**: List of Python dependencies required to run the project.

---

## Model Interpretation

### Feature Importance Example:
The Random Forest model typically identifies these as most important:
1. Credit_per_Month (monthly payment burden)
2. Age (age group and years)
3. Credit amount (loan size)
4. Financial_Stability (savings quality)
5. Duration (loan length)
6. Housing_Score (housing status)
7. Job (employment level)

### Risk Prediction Example:

**Low Risk Characteristics:**
- Age: 35-55 years
- Job Level: 1-2
- Housing: Own
- Savings: Moderate or higher
- Checking: Moderate or higher
- Credit Amount: Reasonable relative to duration
- Monthly Payment: <5% of expected income proxy

**High Risk Characteristics:**
- Age: <30 years
- Job Level: 3-4
- Housing: Rent
- Savings: Little or none
- Checking: Little or none
- Credit Amount: High relative to duration
- Monthly Payment: >10% of expected income proxy

---

## Production Deployment Considerations

1. **Model Versioning**: Track model versions and retraining dates
2. **Feature Monitoring**: Monitor feature distributions for data drift
3. **Model Monitoring**: Track prediction accuracy over time
4. **Explainability**: Generate SHAP values for model decisions
5. **Fairness**: Check for bias across protected attributes
6. **API Wrapping**: Deploy via Flask/FastAPI for REST access
7. **Database Integration**: Connect to customer database for real-time scoring

---

## Troubleshooting

### Common Issues:

1. **ModuleNotFoundError: No module named 'sklearn'**
   ```bash
   pip install scikit-learn
   ```

2. **Memory Error with Large Datasets**
   - Process data in batches
   - Use sparse matrices for categorical features
   - Reduce RandomForest n_estimators

3. **Low Model Performance**
   - Check for data quality issues
   - Verify target variable creation
   - Try hyperparameter tuning with GridSearchCV
   - Add more feature engineering

4. **Class Imbalance Issues**
   - Use class_weight='balanced' in models
   - Apply SMOTE oversampling
   - Adjust decision threshold

---

## Future Enhancements

1. **Hyperparameter Tuning**: GridSearchCV for optimal parameters
2. **Ensemble Methods**: Stacking/Voting classifiers
3. **Deep Learning**: Neural network models
4. **SHAP Explainability**: Per-prediction feature attribution
5. **Fairness Audits**: Bias detection and mitigation
6. **Time Series**: Temporal model performance tracking
7. **Cost-Sensitive Learning**: Incorporate business costs of errors
8. **Feature Selection**: Recursive feature elimination (RFE)

---

## License & Attribution

This project uses the German Credit Dataset, a publicly available benchmark dataset for credit risk assessment.

---

## Contact & Support

For questions or issues with the credit scoring pipeline, please refer to the inline code comments and docstrings for detailed method documentation.

---

**Version**: 1.0  
**Last Updated**: 2024  
**Status**: Production Ready
