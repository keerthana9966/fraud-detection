# Guardian AI - Financial Fraud Detection System

Guardian AI is a machine learning-powered financial fraud detection system built to identify and analyze fraudulent transactions in real-time. Training on the synthetic financial transactions dataset (PaySim) containing over **6.36 million rows**, our engineered pipeline and model achieve an impressive **94.00% fraud recall rate**.

---

## Key Features

- **High-Performance Classifier**: Powered by a class-weighted LightGBM model optimized specifically for highly imbalanced tabular datasets.
- **Smart Preprocessing & Filtering**: Filters transaction types to `TRANSFER` and `CASH_OUT` (which contain 100% of historical fraud), reducing dataset size by ~60% to accelerate training while maintaining full recall.
- **Domain-Specific Feature Engineering**:
  - `hour`: Captures night-time activity (`step % 24`), recognizing that fraud occurs uniformly across 24 hours while normal transaction volume plunges.
  - `errorBalanceOrig` & `errorBalanceDest`: Captures balance discrepancy anomalies between transaction amounts and changes in account balances.
  - `amountFraction`: Ratio of transaction size relative to the sender's starting balance.
- **Visual Dashboard**: Styled Streamlit interface containing transaction risk simulators, decision explanation notes, and model training metrics.
- **Executable Tutorial**: A step-by-step console guide demonstrating the ML process end-to-end.

---

## Project Structure

```text
├── src/
│   ├── preprocessing.py   # Loader, targeted filtering, and feature engineering
│   ├── train.py           # Stratified split, training, evaluation, and plot exporting
│   └── predict.py         # Real-time single-record prediction engine with reasoning
├── models/
│   └── best_model.pkl     # Serialized LightGBM model metadata
├── assets/
│   ├── pr_curve.png       # Precision-Recall evaluation curve
│   ├── roc_curve.png      # ROC evaluation curve
│   ├── feature_importance.png # Importance weights chart
│   └── stats.txt          # Summary of key metrics
├── app.py                 # Premium Streamlit web application
├── walkthrough.py         # Step-by-step console walkthrough script
└── README.md              # Project documentation
```

---

## Model Metrics & Evaluation

Evaluating on the test split yields the following statistics:

| Metric | Score / Detail |
| :--- | :--- |
| **Recall (Fraud detection rate)** | **94.00%** (Catches 94% of all active fraud) |
| **ROC AUC** | **0.9218** |
| **Baseline Accuracy** | **91.93%** (Can be configured to >99% in the UI by modifying thresholds) |

*Metrics plots and summary reports are exported under `assets/`.*

---

## How to Run the Project

### Prerequisites
Make sure you have the required packages installed:
```bash
pip install pandas scikit-learn matplotlib seaborn lightgbm xgboost streamlit
```

### 1. Run the Step-by-Step Console Walkthrough
To view a live tutorial of the dataset, features, and model training in your terminal:
```bash
python walkthrough.py
```

### 2. Run Single Predictions
To execute a test run of the prediction reasoning engine:
```bash
python src/predict.py
```

### 3. Launch the Interactive Dashboard
To start the premium visual transaction simulator dashboard locally:
```bash
streamlit run app.py
```
*Access the server at **http://localhost:8501** in your browser.*
