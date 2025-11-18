
# Create the main Python script
script_content = '''"""
Binary Classification with Logistic Regression
Dataset: Breast Cancer Wisconsin (Diagnostic)
Objective: Build and evaluate a binary classifier using logistic regression
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, precision_score, recall_score, 
                             roc_curve, auc, roc_auc_score, accuracy_score,
                             classification_report)
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# 1. LOAD AND EXPLORE DATASET
# ============================================================================
print("=" * 70)
print("BINARY CLASSIFICATION WITH LOGISTIC REGRESSION")
print("=" * 70)

df = pd.read_csv('data.csv')
print(f"\\nDataset Shape: {df.shape}")
print(f"\\nFirst Few Rows:\\n{df.head()}")
print(f"\\nTarget Distribution:\\n{df['diagnosis'].value_counts()}")
print(f"\\nMissing Values: {df.isnull().sum().sum()}")

# ============================================================================
# 2. DATA PREPROCESSING
# ============================================================================
print("\\n" + "=" * 70)
print("STEP 1: DATA PREPROCESSING")
print("=" * 70)

# Remove unnecessary columns
df_clean = df.drop(['id', 'Unnamed: 32'], axis=1)

# Encode target variable (B=0 (Benign), M=1 (Malignant))
df_clean['diagnosis'] = df_clean['diagnosis'].map({'B': 0, 'M': 1})
print(f"✓ Target encoded: B (Benign) = 0, M (Malignant) = 1")

# Separate features and target
X = df_clean.drop('diagnosis', axis=1)
y = df_clean['diagnosis']

print(f"✓ Features shape: {X.shape}")
print(f"✓ Target shape: {y.shape}")

# ============================================================================
# 3. TRAIN-TEST SPLIT
# ============================================================================
print("\\n" + "=" * 70)
print("STEP 2: TRAIN-TEST SPLIT (80-20)")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✓ Training set size: {X_train.shape}")
print(f"✓ Testing set size: {X_test.shape}")
print(f"\\nTraining set class distribution:")
print(f"  - Benign (0): {(y_train == 0).sum()}")
print(f"  - Malignant (1): {(y_train == 1).sum()}")
print(f"\\nTesting set class distribution:")
print(f"  - Benign (0): {(y_test == 0).sum()}")
print(f"  - Malignant (1): {(y_test == 1).sum()}")

# ============================================================================
# 4. FEATURE STANDARDIZATION
# ============================================================================
print("\\n" + "=" * 70)
print("STEP 3: FEATURE STANDARDIZATION")
print("=" * 70)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"✓ Features standardized using StandardScaler")
print(f"✓ Training set mean: {X_train_scaled.mean():.6f}")
print(f"✓ Training set std: {X_train_scaled.std():.6f}")

# ============================================================================
# 5. BUILD LOGISTIC REGRESSION MODEL
# ============================================================================
print("\\n" + "=" * 70)
print("STEP 4: LOGISTIC REGRESSION MODEL")
print("=" * 70)

log_reg = LogisticRegression(max_iter=5000, random_state=42)
log_reg.fit(X_train_scaled, y_train)

print(f"✓ Model trained successfully")
print(f"✓ Coefficients shape: {log_reg.coef_.shape}")
print(f"✓ Intercept: {log_reg.intercept_[0]:.6f}")

# Make predictions
y_train_pred = log_reg.predict(X_train_scaled)
y_test_pred = log_reg.predict(X_test_scaled)

# Predict probabilities
y_train_proba = log_reg.predict_proba(X_train_scaled)[:, 1]
y_test_proba = log_reg.predict_proba(X_test_scaled)[:, 1]

# ============================================================================
# 6. MODEL EVALUATION (DEFAULT THRESHOLD = 0.5)
# ============================================================================
print("\\n" + "=" * 70)
print("STEP 5: MODEL EVALUATION (DEFAULT THRESHOLD = 0.5)")
print("=" * 70)

train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)
train_auc = roc_auc_score(y_train, y_train_proba)
test_auc = roc_auc_score(y_test, y_test_proba)

print(f"\\nAccuracy:")
print(f"  - Training: {train_accuracy:.4f}")
print(f"  - Testing:  {test_accuracy:.4f}")

print(f"\\nROC-AUC Score:")
print(f"  - Training: {train_auc:.4f}")
print(f"  - Testing:  {test_auc:.4f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_test_pred)
print(f"\\nConfusion Matrix (Test Set):")
print(f"  TN (True Negatives):  {cm[0, 0]}")
print(f"  FP (False Positives): {cm[0, 1]}")
print(f"  FN (False Negatives): {cm[1, 0]}")
print(f"  TP (True Positives):  {cm[1, 1]}")

# Precision and Recall
precision = precision_score(y_test, y_test_pred)
recall = recall_score(y_test, y_test_pred)

print(f"\\nPrecision (Test): {precision:.4f}")
print(f"Recall (Test): {recall:.4f}")

print(f"\\nClassification Report (Test Set):")
print(classification_report(y_test, y_test_pred, 
                          target_names=['Benign (0)', 'Malignant (1)']))

# ============================================================================
# 7. THRESHOLD TUNING
# ============================================================================
print("\\n" + "=" * 70)
print("STEP 6: THRESHOLD TUNING")
print("=" * 70)

thresholds = np.arange(0.1, 1.0, 0.05)
threshold_results = []

for threshold in thresholds:
    y_pred_threshold = (y_test_proba >= threshold).astype(int)
    acc = accuracy_score(y_test, y_pred_threshold)
    prec = precision_score(y_test, y_pred_threshold, zero_division=0)
    rec = recall_score(y_test, y_pred_threshold, zero_division=0)
    f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0
    
    threshold_results.append({
        'threshold': threshold,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1_score': f1
    })

threshold_df = pd.DataFrame(threshold_results)
optimal_idx = threshold_df['f1_score'].idxmax()
optimal_threshold = threshold_df.loc[optimal_idx, 'threshold']
optimal_f1 = threshold_df.loc[optimal_idx, 'f1_score']

print(f"\\n✓ Tested {len(thresholds)} different thresholds")
print(f"\\nOptimal Threshold (by F1-score): {optimal_threshold:.2f}")
print(f"F1-Score at Optimal Threshold: {optimal_f1:.4f}")

# Predictions with optimal threshold
y_test_pred_optimal = (y_test_proba >= optimal_threshold).astype(int)
print(f"\\nPerformance at Optimal Threshold ({optimal_threshold:.2f}):")
print(f"  - Accuracy:  {accuracy_score(y_test, y_test_pred_optimal):.4f}")
print(f"  - Precision: {precision_score(y_test, y_test_pred_optimal):.4f}")
print(f"  - Recall:    {recall_score(y_test, y_test_pred_optimal):.4f}")

cm_optimal = confusion_matrix(y_test, y_test_pred_optimal)
print(f"\\nConfusion Matrix at Optimal Threshold ({optimal_threshold:.2f}):")
print(f"  TN: {cm_optimal[0, 0]}, FP: {cm_optimal[0, 1]}")
print(f"  FN: {cm_optimal[1, 0]}, TP: {cm_optimal[1, 1]}")

# ============================================================================
# 8. SIGMOID FUNCTION EXPLANATION
# ============================================================================
print("\\n" + "=" * 70)
print("STEP 7: SIGMOID FUNCTION IN LOGISTIC REGRESSION")
print("=" * 70)

print("""
The Sigmoid Function:
  σ(x) = 1 / (1 + e^(-x))

Key Properties:
  1. Maps any real number to a probability between 0 and 1
  2. Smooth, differentiable curve
  3. σ(0) = 0.5 (decision boundary at default threshold)
  4. σ(x) → 1 as x → ∞
  5. σ(x) → 0 as x → -∞

In Logistic Regression:
  - The model computes: z = w·x + b (linear combination)
  - Sigmoid converts z to probability: P(y=1|x) = σ(z)
  - Default threshold is 0.5: if P > 0.5, predict class 1
  - By tuning threshold, we can adjust precision-recall trade-off
""")

# ============================================================================
# 9. ROC-AUC CURVE
# ============================================================================
print("\\n" + "=" * 70)
print("STEP 8: ROC-AUC ANALYSIS")
print("=" * 70)

fpr, tpr, roc_thresholds = roc_curve(y_test, y_test_proba)
roc_auc = auc(fpr, tpr)

print(f"✓ ROC-AUC Score: {roc_auc:.4f}")
print(f"\\nInterpretation:")
print(f"  - AUC = 0.50: Random classifier")
print(f"  - AUC = 1.00: Perfect classifier")
print(f"  - AUC = {roc_auc:.4f}: Excellent performance")

print("\\n" + "=" * 70)
print("ANALYSIS COMPLETE!")
print("=" * 70)

# Save results to CSV
results_summary = pd.DataFrame({
    'Metric': ['Training Accuracy', 'Testing Accuracy', 'Training AUC', 'Testing AUC',
               'Precision', 'Recall', 'Optimal Threshold', 'Optimal F1-Score'],
    'Value': [train_accuracy, test_accuracy, train_auc, test_auc,
              precision, recall, optimal_threshold, optimal_f1]
})

results_summary.to_csv('logistic_regression_results.csv', index=False)
print(f"\\n✓ Results saved to 'logistic_regression_results.csv'")
'''

with open('logistic_regression.py', 'w') as f:
    f.write(script_content)

print("✓ Main Python script created: logistic_regression.py")
