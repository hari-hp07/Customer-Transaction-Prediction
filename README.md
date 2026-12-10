
# Bank Customer Transaction Prediction Pipeline


## Dataset
Due to GitHub's file size limits, the dataset (`cust_trans.csv`, 288 MB) is hosted in GitHub Releases:
* [Download cust_trans.csv](https://github.com/hari-hp07/Customer-Transaction-Prediction/releases/download/DATASET/cust_trans.csv)
*


This repository contains a production-grade, end-to-end machine learning classification pipeline designed to proactively predict whether a bank customer will make a transaction in the future. Dealing with high-dimensional anonymized features (200 variables) and extreme class imbalance (~10% positive class), the project implements custom pipeline-safe transformers, stratified validation, and automated threshold optimization.

## 📌 Project Overview & Objectives
- **Goal**: Build a highly robust classification model predicting binary transaction behavior (`target` variable: `0` or `1`).
- **Key Challenge 1**: 200 anonymized numerical features (`var_0` to `var_199`) with no domain labels.
- **Key Challenge 2**: Severe class imbalance (10.05% positive target class, 89.95% negative).
- **Solution**: Engineered robust row-wise statistical features (mean, standard deviation, skewness, kurtosis, etc.) inside a leakage-free `scikit-learn` Pipeline framework, evaluated with 5-Fold Stratified Cross-Validation.



## 🛠️ System Architecture & Pipeline Design
```

                     +----------------------------+
                     |     Raw Customer Data      |
                     |    (200,000 x 202 cols)    |
                     +--------------+-------------+
                                    |
                                    v
                     +----------------------------+
                     |   Stratified Train/Test    |
                     |        (80% / 20%)         |
                     +--------------+-------------+
                                    |
            +-----------------------+-----------------------+
            | (Train Split)                                 | (Test Split Isolated)
            v                                               v
+---------------------------+                   +---------------------------+
|  Row-Wise Stats Custom    |                   |  Row-Wise Stats Custom    |
|  Transformer (Fit/Trans)  |                   |  Transformer (Transform)  |
+------------+--------------+                   +------------+--------------+
             |                                               |
             v                                               v
+---------------------------+                   +---------------------------+
|     Feature Scaling       |                   |     Feature Scaling       |
|   (StandardScaler)        |                   |      (Apply Rules)        |
+------------+--------------+                   +------------+--------------+
             |                                               |
             v                                               v
+---------------------------+                   +---------------------------+
|  Stratified K-Fold CV &   |                   |   Evaluate Final Champion |
|   Hyperparameter Search   |                   |    Serialized Pipeline    |
+---------------------------+                   +---------------------------+


## 📊 Model Performance Matrix

Models were tuned on a stratified training subset using a 3-fold search strategy and evaluated on a completely isolated test set (40,000 samples):

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Champion)** | **79.29%** | **29.54%** | **76.57%** | **0.4263** | **0.8602** | **0.5063** |
| **LightGBM** | 86.74% | 39.27% | 58.56% | 0.4701 | 0.8560 | 0.4812 |
| **Random Forest** | 88.42% | 39.14% | 27.39% | 0.3223 | 0.7702 | 0.3133 |
| **Decision Tree** | 69.25% | 15.35% | 45.62% | 0.2297 | 0.6186 | 0.1601 |

### Key Takeaways:
- **Logistic Regression** achieved the highest overall discriminative ability with a **ROC-AUC of 0.8602** and a **PR-AUC of 0.5063**, making it the recommended champion model for production deployment.
- **LightGBM** served as a highly competitive challenger, and was used to demonstrate **decision threshold tuning** (optimizing the F1-score to 0.4796 at a threshold of **0.5428** to control for class imbalance).

---

## 🚀 Key Features Implemented
1. **Leakage-Free Custom Transformer**: `RowWiseStatsTransformer` implements scikit-learn's `BaseEstimator` and `TransformerMixin` to compute row summary features (sum, min, max, mean, std, skew, kurtosis, median) safely inside cross-validation splits.
2. **Robust Validation Framework**: Implemented Stratified K-Fold validation to guarantee equal class distributions in every fold.
3. **Model Explainability**: Leveraged global feature importances from LightGBM to identify key split-driving features (such as `var_6` and `var_110`).
4. **Production Verification**: The champion pipeline was serialized via `joblib` as `champion_transaction_pipeline.joblib` and successfully verified for 100% numerical prediction reproducibility.

---

## 💻 Getting Started

### Prerequisites
Install the required production dependencies:
```bash
pip install pandas numpy scikit-learn lightgbm joblib matplotlib seaborn


### Running the Pipeline
To load the pipeline and perform inference on new customer transactions:

import joblib
import pandas as pd
 
# Load the serialized production pipeline
pipeline = joblib.load('champion_transaction_pipeline.joblib')

# Load your raw unseen data (must contain the 200 raw 'var_' columns)
new_data = pd.read_csv('unseen_customers.csv')

# Generate predictions and probabilities safely
predictions = pipeline.predict(new_data)
probabilities = pipeline.predict_proba(new_data)[:, 1]

new_data['prediction'] = predictions
new_data['transaction_probability'] = probabilities
```
```

