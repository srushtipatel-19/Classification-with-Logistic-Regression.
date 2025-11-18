
# Threshold tuning analysis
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

print("Threshold Tuning Results:")
print(threshold_df.to_string())

# Find optimal threshold based on F1-score
optimal_idx = threshold_df['f1_score'].idxmax()
optimal_threshold = threshold_df.loc[optimal_idx, 'threshold']
optimal_f1 = threshold_df.loc[optimal_idx, 'f1_score']

print(f"\nOptimal Threshold (by F1-score): {optimal_threshold:.2f}")
print(f"F1-Score at Optimal Threshold: {optimal_f1:.4f}")

# Predictions with optimal threshold
y_test_pred_optimal = (y_test_proba >= optimal_threshold).astype(int)
print(f"\nPerformance at Optimal Threshold ({optimal_threshold:.2f}):")
print(f"Accuracy: {accuracy_score(y_test, y_test_pred_optimal):.4f}")
print(f"Precision: {precision_score(y_test, y_test_pred_optimal):.4f}")
print(f"Recall: {recall_score(y_test, y_test_pred_optimal):.4f}")

# Confusion matrix at optimal threshold
cm_optimal = confusion_matrix(y_test, y_test_pred_optimal)
print(f"\nConfusion Matrix (Optimal Threshold={optimal_threshold:.2f}):")
print(cm_optimal)

# ROC curve data
fpr, tpr, roc_thresholds = roc_curve(y_test, y_test_proba)

print("\n✓ Threshold tuning analysis complete!")
