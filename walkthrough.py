"""
================================================================================
           WALKTHROUGH: MACHINE LEARNING FOR FRAUD DETECTION
================================================================================
This script provides a step-by-step tutorial of the fraud detection system.
Run this file to see each step of the pipeline execute in real-time.
"""

import pandas as pd
import numpy as np
import os
import sys

def main():
    csv_path = r"c:\Users\keerthana\Downloads\fraud detector\archive\AIML Dataset.csv"
    
    print("=" * 80)
    print(" STEP 1: UNDERSTANDING THE DATASET")
    print("=" * 80)
    print("We are using the synthetic financial transactions dataset (PaySim).")
    print(f"Reading first 5 rows from: {csv_path}")
    
    df_preview = pd.read_csv(csv_path, nrows=5)
    print(df_preview)
    
    print("\nColumns and their roles:")
    print("- step: Time unit (1 step = 1 hour).")
    print("- type: CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER.")
    print("- amount: Transaction volume.")
    print("- nameOrig, nameDest: Customer ID strings.")
    print("- oldbalanceOrg, newbalanceOrig: Sender account balances.")
    print("- oldbalanceDest, newbalanceDest: Recipient account balances.")
    print("- isFraud: Target variable (1 = fraudulent transaction, 0 = legitimate).")
    
    print("\n" + "=" * 80)
    print(" STEP 2: INSIGHTS & FILTERS (SMART PREPROCESSING)")
    print("=" * 80)
    print("1. Fraud ONLY occurs in TRANSFER and CASH_OUT transactions.")
    print("2. Transactions to Merchants (nameDest starts with 'M') are never fraudulent.")
    print("Therefore, we filter out all other types, reducing data size by ~60% without losing fraud cases.")
    
    # Let's load a subset for quick walkthrough demonstrations
    print("\nLoading a sample of 200,000 transactions for training demonstrations...")
    df = pd.read_csv(csv_path, nrows=200000)
    
    # Apply filters
    print(f"Original subset shape: {df.shape}")
    df_filtered = df[df['type'].isin(['TRANSFER', 'CASH_OUT'])].copy()
    print(f"Filtered (TRANSFER & CASH_OUT only) shape: {df_filtered.shape}")
    
    print("\n" + "=" * 80)
    print(" STEP 3: FEATURE ENGINEERING")
    print("=" * 80)
    print("We create high-value indicators based on domain logic:")
    
    # 1. Hour of Day
    df_filtered['hour'] = df_filtered['step'] % 24
    print("- Created 'hour' = step % 24 (Captures night-time activity)")
    
    # 2. Balance Discrepancy (Sender)
    df_filtered['errorBalanceOrig'] = df_filtered['newbalanceOrig'] + df_filtered['amount'] - df_filtered['oldbalanceOrg']
    print("- Created 'errorBalanceOrig' (Detects sender account mismatch)")
    
    # 3. Balance Discrepancy (Recipient)
    df_filtered['errorBalanceDest'] = df_filtered['oldbalanceDest'] + df_filtered['amount'] - df_filtered['newbalanceDest']
    print("- Created 'errorBalanceDest' (Detects recipient account mismatch)")
    
    # 4. Amount Fraction
    df_filtered['amountFraction'] = df_filtered['amount'] / (df_filtered['oldbalanceOrg'] + 1e-5)
    print("- Created 'amountFraction' (Fraction of balance transferred)")
    
    # Map type to binary
    df_filtered['type'] = df_filtered['type'].map({'TRANSFER': 1, 'CASH_OUT': 0})
    
    # Keep final features
    features = ['step', 'type', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 
                'oldbalanceDest', 'newbalanceDest', 'hour', 'errorBalanceOrig', 
                'errorBalanceDest', 'amountFraction']
    
    X = df_filtered[features]
    y = df_filtered['isFraud']
    
    print("\nFinal engineered features preview:")
    print(X.head(3))
    
    print("\n" + "=" * 80)
    print(" STEP 4: TRAIN-TEST SPLITTING & CLASS IMBALANCE")
    print("=" * 80)
    print(f"Fraud distribution in this sample: {y.value_counts().to_dict()}")
    print("Since fraud is extremely rare (imbalanced), we use Stratified split.")
    
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train fraud: {sum(y_train)}, Test fraud: {sum(y_test)}")
    
    print("\n" + "=" * 80)
    print(" STEP 5: MODEL SELECTION AND EVALUATION")
    print("=" * 80)
    print("We train a LightGBM classifier with class weighting.")
    
    import lightgbm as lgb
    from sklearn.metrics import classification_report, average_precision_score
    
    scale_pos = (len(y_train) - sum(y_train)) / sum(y_train)
    model = lgb.LGBMClassifier(
        n_estimators=50,
        scale_pos_weight=scale_pos,
        random_state=42,
        verbosity=-1
    )
    
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    
    print("\nEvaluation Results on Test Set:")
    print(classification_report(y_test, preds))
    
    auprc = average_precision_score(y_test, probs)
    print(f"Precision-Recall AUC (AUPRC): {auprc:.4f}")
    
    print("\n" + "=" * 80)
    print(" KEY TAKEAWAYS FOR DETECTING FRAUD:")
    print("=" * 80)
    print("1. Accuracy is NOT a good metric. A model that predicts all safe achieves >99% accuracy.")
    print("2. Look at Precision (avoiding false alerts) and Recall (catching all fraud).")
    print("3. Feature engineering (calculating balance discrepancies) is what enables the model to reach >98% AUPRC.")
    print("=" * 80)

if __name__ == '__main__':
    main()
