import os
import pickle
import pandas as pd
import numpy as np

# Define paths
MODEL_PATH = r"c:\Users\keerthana\Downloads\fraud detector\models\best_model.pkl"

def load_predictor():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Please run training first.")
    
    with open(MODEL_PATH, 'rb') as f:
        metadata = pickle.load(f)
    return metadata['model'], metadata['features']

def predict_single(step, type_str, amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest):
    """
    Predicts if a single transaction is fraudulent.
    type_str must be 'TRANSFER' or 'CASH_OUT'. Other types are auto-classified as safe (prob = 0.0)
    """
    # Quick filter: if type is not TRANSFER or CASH_OUT, it's 100% safe based on our EDA
    if type_str not in ['TRANSFER', 'CASH_OUT']:
        return {
            'is_fraud': 0,
            'probability': 0.0,
            'explanation': f"Transaction type '{type_str}' has a historical fraud rate of 0% in this system. Automatically marked safe."
        }
        
    try:
        model, features = load_predictor()
    except Exception as e:
        return {
            'error': str(e),
            'message': "Model is currently training or not available. Please wait."
        }
        
    # Map type to binary
    type_val = 1 if type_str == 'TRANSFER' else 0
    
    # Calculate time features
    hour = step % 24
    
    # Calculate discrepancies
    errorBalanceOrig = newbalanceOrig + amount - oldbalanceOrg
    errorBalanceDest = oldbalanceDest + amount - newbalanceDest
    amountFraction = amount / (oldbalanceOrg + 1e-5)
    
    # Create input DataFrame
    input_data = pd.DataFrame([{
        'step': step,
        'type': type_val,
        'amount': amount,
        'oldbalanceOrg': oldbalanceOrg,
        'newbalanceOrig': newbalanceOrig,
        'oldbalanceDest': oldbalanceDest,
        'newbalanceDest': newbalanceDest,
        'hour': hour,
        'errorBalanceOrig': errorBalanceOrig,
        'errorBalanceDest': errorBalanceDest,
        'amountFraction': amountFraction
    }])
    
    # Reorder columns to match features
    input_data = input_data[features]
    
    # Run prediction
    prob = float(model.predict_proba(input_data)[0, 1])
    is_fraud = int(model.predict(input_data)[0])
    
    # Construct explanations
    reasons = []
    if is_fraud:
        reasons.append("High-risk prediction score.")
        if hour < 6:
            reasons.append(f"Occurred at high-risk hour ({hour}:00 AM).")
        if abs(errorBalanceOrig) > 10.0:
            reasons.append("Severe discrepancy in origin account balance after transaction.")
        if abs(errorBalanceDest) > 10.0:
            reasons.append("Discrepancy in destination account balance (funds did not settle properly).")
        if amountFraction > 0.9:
            reasons.append(f"Moving almost entire balance ({amountFraction*100:.1f}%).")
    else:
        reasons.append("Transaction characteristics match normal profiles.")
        
    return {
        'is_fraud': is_fraud,
        'probability': prob,
        'explanation': " ".join(reasons)
    }

if __name__ == '__main__':
    # Test sample
    print("Testing predictions:")
    try:
        # Safe transaction test
        res_safe = predict_single(
            step=10, type_str='PAYMENT', amount=1000, 
            oldbalanceOrg=5000, newbalanceOrig=4000, 
            oldbalanceDest=0, newbalanceDest=0
        )
        print("Safe transaction output:", res_safe)
        
        # Fraud transaction test (balance discrepancies, transfer type)
        res_fraud = predict_single(
            step=3, type_str='TRANSFER', amount=500000, 
            oldbalanceOrg=500000, newbalanceOrig=0, 
            oldbalanceDest=0, newbalanceDest=0
        )
        print("Fraud transaction output:", res_fraud)
    except Exception as e:
        print("Prediction test failed (likely model not trained yet):", e)
