import pandas as pd
import numpy as np

def preprocess_data(df):
    """
    Applies filtering and feature engineering to raw PaySim dataset.
    """
    # 1. Filter for only TRANSFER and CASH_OUT transactions (where all fraud resides)
    df = df[df['type'].isin(['TRANSFER', 'CASH_OUT'])].copy()
    
    # 2. Encode categorical 'type' as binary (1 for TRANSFER, 0 for CASH_OUT)
    df['type'] = df['type'].map({'TRANSFER': 1, 'CASH_OUT': 0})
    
    # 3. Engineer Time Features
    df['hour'] = df['step'] % 24
    
    # 4. Engineer Balance Discrepancy Features
    # Under normal circumstances: newbalance = oldbalance - amount (for sender)
    # discrepancy = newbalance + amount - oldbalance
    df['errorBalanceOrig'] = df['newbalanceOrig'] + df['amount'] - df['oldbalanceOrg']
    
    # Under normal circumstances: newbalance = oldbalance + amount (for recipient)
    # discrepancy = oldbalance + amount - newbalance
    df['errorBalanceDest'] = df['oldbalanceDest'] + df['amount'] - df['newbalanceDest']
    
    # 5. Fraction of origin balance being moved
    df['amountFraction'] = df['amount'] / (df['oldbalanceOrg'] + 1e-5)
    
    # Drop columns that are IDs or do not generalize
    cols_to_drop = ['nameOrig', 'nameDest', 'isFlaggedFraud']
    for col in cols_to_drop:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)
            
    return df

def load_and_preprocess(file_path):
    """
    Loads raw CSV efficiently and returns preprocessed feature and target DataFrames.
    """
    use_cols = ['step', 'type', 'amount', 'oldbalanceOrg', 'newbalanceOrig', 
                'nameOrig', 'nameDest', 'oldbalanceDest', 'newbalanceDest', 
                'isFraud', 'isFlaggedFraud']
    
    print("Loading raw transaction data...")
    # Load using chunks or direct reading (since we only read relevant columns)
    df = pd.read_csv(file_path, usecols=use_cols)
    print(f"Loaded raw dataset with shape: {df.shape}")
    
    print("Applying preprocessing and feature engineering...")
    df_processed = preprocess_data(df)
    print(f"Processed dataset shape: {df_processed.shape}")
    
    # Separate features and target
    X = df_processed.drop(columns=['isFraud'])
    y = df_processed['isFraud']
    
    return X, y
