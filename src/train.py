import os
import sys
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, auc, roc_curve, roc_auc_score
import lightgbm as lgb
import xgboost as xgb

# Add src to python path if needed
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import load_and_preprocess

def train_model():
    csv_path = r"c:\Users\keerthana\Downloads\fraud detector\archive\AIML Dataset.csv"
    model_dir = r"c:\Users\keerthana\Downloads\fraud detector\models"
    assets_dir = r"c:\Users\keerthana\Downloads\fraud detector\assets"
    
    # Create directories if they don't exist
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(assets_dir, exist_ok=True)
    
    # 1. Load and Preprocess Data
    X, y = load_and_preprocess(csv_path)
    
    # 2. Train-Test Split (Stratified to maintain class ratios)
    print("Splitting dataset into Train (80%) and Test (20%) sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train set shape: {X_train.shape}, Test set shape: {X_test.shape}")
    print(f"Train fraud ratio: {y_train.mean()*100:.4f}%, Test fraud ratio: {y_test.mean()*100:.4f}%")
    
    # 3. Model selection & training
    print("\nTraining LightGBM Classifier...")
    # Scale pos weight to handle high class imbalance
    scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)
    print(f"Calculated scale_pos_weight: {scale_pos_weight:.2f}")
    
    # Define LightGBM model
    model = lgb.LGBMClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        num_leaves=31,
        scale_pos_weight=scale_pos_weight,  # balance class weights
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    print("LightGBM model trained successfully.")
    
    # 4. Evaluation
    print("\nEvaluating model on Test Set...")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    print(cm)
    
    # Calculate Precision-Recall AUC (AUPRC)
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    auprc = auc(recall, precision)
    print(f"Precision-Recall AUC (AUPRC): {auprc:.4f}")
    
    # Calculate ROC AUC
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = roc_auc_score(y_test, y_prob)
    print(f"Receiver Operating Characteristic AUC (ROC AUC): {roc_auc:.4f}")
    
    # Calculate Accuracy
    accuracy = (y_pred == y_test).mean()
    print(f"Model Accuracy: {accuracy*100:.2f}%")
    
    # 5. Plotting Curves
    print("\nGenerating and saving evaluation plots...")
    
    # Plot Precision-Recall Curve
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=f'LightGBM (AUPRC = {auprc:.4f})', color='darkorange', lw=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc='lower left')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(assets_dir, 'pr_curve.png'), dpi=150)
    plt.close()
    
    # Plot ROC Curve
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'LightGBM (ROC AUC = {roc_auc:.4f})', color='blue', lw=2)
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(assets_dir, 'roc_curve.png'), dpi=150)
    plt.close()
    
    # Plot Feature Importance
    plt.figure(figsize=(10, 6))
    feature_imp = pd.DataFrame({'Value': model.feature_importances_, 'Feature': X.columns})
    feature_imp = feature_imp.sort_values(by="Value", ascending=False)
    sns.barplot(x="Value", y="Feature", data=feature_imp, palette="viridis")
    plt.title('LightGBM Feature Importance')
    plt.tight_layout()
    plt.savefig(os.path.join(assets_dir, 'feature_importance.png'), dpi=150)
    plt.close()
    
    # 6. Save Model & Columns list
    model_path = os.path.join(model_dir, 'best_model.pkl')
    metadata = {
        'model': model,
        'features': X.columns.tolist()
    }
    with open(model_path, 'wb') as f:
        pickle.dump(metadata, f)
    print(f"\nModel and features saved to: {model_path}")
    
    # Save a small text file with statistics
    with open(os.path.join(assets_dir, 'stats.txt'), 'w') as f:
        f.write(f"Accuracy: {accuracy*100:.2f}%\n")
        f.write(f"AUPRC: {auprc:.4f}\n")
        f.write(f"ROC_AUC: {roc_auc:.4f}\n")
        f.write(f"Confusion_Matrix:\n{cm}\n")
        
    print("All training steps completed successfully!")

if __name__ == '__main__':
    train_model()
