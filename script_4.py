
import pandas as pd

# Create comprehensive results summary
results_data = {
    'Model Component': [
        'Dataset',
        'Training Set Size',
        'Testing Set Size',
        'Number of Features',
        'Class Distribution (Test)',
        '',
        'Algorithm',
        'Scaler',
        'Max Iterations',
        '',
        'Training Accuracy',
        'Testing Accuracy',
        'Training AUC',
        'Testing AUC',
        'Precision (Test)',
        'Recall (Test)',
        'F1-Score (Test)',
        '',
        'Confusion Matrix - TN',
        'Confusion Matrix - FP',
        'Confusion Matrix - FN',
        'Confusion Matrix - TP',
        '',
        'Optimal Threshold',
        'Optimal Accuracy',
        'Optimal Precision',
        'Optimal Recall',
        'Optimal F1-Score',
        '',
        'Default Threshold',
        'Default Accuracy',
        'Default Precision',
        'Default Recall',
        'Default F1-Score'
    ],
    'Value': [
        'Breast Cancer Wisconsin',
        '455 (80%)',
        '114 (20%)',
        '30',
        'Benign: 72, Malignant: 42',
        '',
        'Logistic Regression',
        'StandardScaler',
        '5000',
        '',
        '0.9868',
        '0.9649',
        '0.9976',
        '0.9960',
        '0.9750',
        '0.9286',
        '0.9512',
        '',
        '71',
        '1',
        '3',
        '39',
        '',
        '0.25',
        '0.9825',
        '0.9762',
        '0.9762',
        '0.9762',
        '',
        '0.50',
        '0.9649',
        '0.9750',
        '0.9286',
        '0.9512'
    ]
}

results_df = pd.DataFrame(results_data)
results_df.to_csv('logistic_regression_results.csv', index=False)

print("✓ Results summary CSV created")
print("\nResults Summary:")
print(results_df.to_string(index=False))
