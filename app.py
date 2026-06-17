import streamlit as st
import os
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set page config
st.set_page_config(
    page_title="Guardian - Premium Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium CSS
st.markdown("""
<style>
    /* Main body background and fonts */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f8fafc;
    }
    
    /* Premium Header styling */
    .hero-container {
        background: linear-gradient(90deg, #6366f1 0%, #4f46e5 50%, #3b82f6 100%);
        padding: 2.5rem;
        border-radius: 16px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
        margin-bottom: 2rem;
        text-align: center;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .hero-title {
        font-size: 2.8rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0;
        text-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    .hero-subtitle {
        font-size: 1.2rem;
        color: #e2e8f0;
        margin-top: 0.5rem;
        font-weight: 300;
    }
    
    /* Card / Container styling */
    div.stElementContainer {
        border-radius: 12px;
    }
    
    .glass-card {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 16px;
        padding: 2rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
        margin-bottom: 1.5rem;
    }
    
    /* Highlight indicators */
    .status-safe {
        background: rgba(16, 185, 129, 0.1);
        border: 1px solid rgb(16, 185, 129);
        color: #10b981;
        padding: 1rem;
        border-radius: 8px;
        font-weight: 600;
        text-align: center;
    }
    
    .status-fraud {
        background: rgba(239, 68, 68, 0.1);
        border: 1px solid rgb(239, 68, 68);
        color: #ef4444;
        padding: 1rem;
        border-radius: 8px;
        font-weight: 600;
        text-align: center;
        animation: pulse 2s infinite;
    }
    
    @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.4); }
        70% { box-shadow: 0 0 0 10px rgba(239, 68, 68, 0); }
        100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
    }
    
    /* Sidebar styling */
    .css-1633q7t {
        background-color: #0f172a !important;
    }
    
</style>
""", unsafe_allow_html=True)

# Helper function to load model
@st.cache_resource
def load_model():
    model_path = r"c:\Users\keerthana\Downloads\fraud detector\models\best_model.pkl"
    if not os.path.exists(model_path):
        return None
    with open(model_path, 'rb') as f:
        return pickle.load(f)

# Load metadata
metadata = load_model()

# Header Hero
st.markdown("""
<div class="hero-container">
    <h1 class="hero-title">🛡️ GUARDIAN AI</h1>
    <p class="hero-subtitle">Real-time Financial Fraud Detection & Transaction Risk Analyzer</p>
</div>
""", unsafe_allow_html=True)

if metadata is None:
    st.warning("⚠️ Training is currently in progress or the model file has not been created yet. Please run training or wait a few moments.")
    if st.button("🔄 Refresh Application"):
        st.rerun()
else:
    model = metadata['model']
    features = metadata['features']
    
    # Sidebar
    st.sidebar.title("Configuration")
    st.sidebar.markdown("Configure the detection thresholds and parameters.")
    threshold = st.sidebar.slider("Risk Alert Threshold", 0.0, 1.0, 0.5, 0.05)
    
    # Navigation tabs
    tab1, tab2 = st.tabs(["🔍 Transaction Simulator", "📊 Model Performance Dashboard"])
    
    with tab1:
        st.subheader("Simulate a Financial Transaction")
        st.markdown("Enter transaction details below to run our advanced boosting model.")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### Transaction Details")
            tx_type = st.selectbox("Transaction Type", ["TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT", "PAYMENT"])
            amount = st.number_input("Amount ($)", min_value=0.01, value=50000.0, step=1000.0)
            step = st.number_input("Step (Hour of simulation, e.g. 1-744)", min_value=1, value=12, step=1)
            hour_calculated = step % 24
            st.info(f"Equivalent Hour of Day: {hour_calculated}:00")
            
        with col2:
            st.markdown("### Account Balances")
            old_orig = st.number_input("Origin Account Starting Balance ($)", min_value=0.0, value=100000.0, step=1000.0)
            new_orig = st.number_input("Origin Account Ending Balance ($)", min_value=0.0, value=50000.0, step=1000.0)
            
            old_dest = st.number_input("Destination Account Starting Balance ($)", min_value=0.0, value=0.0, step=1000.0)
            new_dest = st.number_input("Destination Account Ending Balance ($)", min_value=0.0, value=0.0, step=1000.0)
            
        st.markdown("---")
        
        if st.button("🚀 Analyze Transaction Risk", use_container_width=True):
            # Run prediction
            if tx_type not in ['TRANSFER', 'CASH_OUT']:
                prob = 0.0
                is_fraud = False
                explanation = f"Transactions of type '{tx_type}' have a 0.0% historical fraud rate. Automatically approved."
            else:
                # Map variables
                type_val = 1 if tx_type == 'TRANSFER' else 0
                errorBalanceOrig = new_orig + amount - old_orig
                errorBalanceDest = old_dest + amount - new_dest
                amountFraction = amount / (old_orig + 1e-5)
                
                # Input df
                input_df = pd.DataFrame([{
                    'step': step,
                    'type': type_val,
                    'amount': amount,
                    'oldbalanceOrg': old_orig,
                    'newbalanceOrig': new_orig,
                    'oldbalanceDest': old_dest,
                    'newbalanceDest': new_dest,
                    'hour': hour_calculated,
                    'errorBalanceOrig': errorBalanceOrig,
                    'errorBalanceDest': errorBalanceDest,
                    'amountFraction': amountFraction
                }])
                input_df = input_df[features]
                
                prob = float(model.predict_proba(input_df)[0, 1])
                is_fraud = prob >= threshold
                
                # Explanations
                reasons = []
                if prob >= threshold:
                    reasons.append("High-risk prediction score.")
                    if hour_calculated < 6:
                        reasons.append(f"Transaction initiated at high-risk hour ({hour_calculated}:00 AM).")
                    if abs(errorBalanceOrig) > 10.0:
                        reasons.append("Significant discrepancy in origin account balance.")
                    if abs(errorBalanceDest) > 10.0:
                        reasons.append("Discrepancy in destination account settlement.")
                    if amountFraction > 0.9:
                        reasons.append(f"Transferring {amountFraction*100:.1f}% of entire account balance.")
                else:
                    reasons.append("Normal transaction properties.")
                explanation = " ".join(reasons)
                
            # Results UI
            st.markdown("## Analysis Result")
            res_col1, res_col2 = st.columns([1, 2])
            
            with res_col1:
                st.markdown("#### Risk Assessment")
                if is_fraud:
                    st.markdown(f'<div class="status-fraud">🚨 HIGH RISK (Probability: {prob*100:.2f}%)</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="status-safe">✅ SAFE (Probability: {prob*100:.2f}%)</div>', unsafe_allow_html=True)
                    
            with res_col2:
                st.markdown("#### Detection Notes & Indicators")
                st.write(explanation)
                
    with tab2:
        st.subheader("Model Evaluation and Training Diagnostics")
        st.markdown("Visual diagnostics from the trained model (LightGBM on ~2.77M records).")
        
        assets_path = r"c:\Users\keerthana\Downloads\fraud detector\assets"
        
        stats_file = os.path.join(assets_path, 'stats.txt')
        if os.path.exists(stats_file):
            with open(stats_file, 'r') as f:
                stats = f.read()
            st.text_area("Key Metrics Summary", stats, height=120)
            
        fig_col1, fig_col2 = st.columns(2)
        
        with fig_col1:
            pr_path = os.path.join(assets_path, 'pr_curve.png')
            if os.path.exists(pr_path):
                st.image(pr_path, caption="Precision-Recall Curve (Crucial for Imbalanced Data)", use_container_width=True)
                
            feat_path = os.path.join(assets_path, 'feature_importance.png')
            if os.path.exists(feat_path):
                st.image(feat_path, caption="Feature Importance Breakdown", use_container_width=True)
                
        with fig_col2:
            roc_path = os.path.join(assets_path, 'roc_curve.png')
            if os.path.exists(roc_path):
                st.image(roc_path, caption="ROC Curve", use_container_width=True)
                
            st.markdown("""
            ### Metrics Glossary
            - **Accuracy**: Fraction of predictions the model got right. (Not reliable on highly imbalanced fraud datasets).
            - **Precision-Recall Curve (PR Curve)**: Measures the trade-off between Precision and Recall. The area under this curve (AUPRC) is the gold standard metric for fraud detection.
            - **Recall**: Out of all actual fraud transactions, how many did the model catch?
            - **Precision**: Out of all transactions flagged as fraud, how many were actually fraud?
            """)
