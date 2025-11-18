# Binary Classification with Logistic Regression

## Project Overview

This project demonstrates a complete **binary classification pipeline** using **Logistic Regression** on the Breast Cancer Wisconsin (Diagnostic) dataset. The objective is to classify tumors as either **Benign (B)** or **Malignant (M)** based on cell nucleus features.

### Dataset Information
- **Name**: Breast Cancer Wisconsin (Diagnostic)
- **Samples**: 569 patients
- **Features**: 30 numerical features extracted from cell nuclei
- **Target**: Binary - Benign (0) or Malignant (1)
- **Class Distribution**: 
  - Benign: 357 samples
  - Malignant: 212 samples

---

## Project Structure

```
binary_classification_logistic_regression/
│
├── logistic_regression.py              # Main Python script
├── confusion_matrix.png                # Confusion matrix visualization
├── roc_curve.png                       # ROC curve visualization
├── threshold_tuning.png                # Threshold tuning analysis
├── sigmoid_function.png                # Sigmoid function explanation
├── probability_distribution.png        # Predicted probability distribution
├── performance_comparison.png          # Performance metrics comparison
├── logistic_regression_results.csv     # Model results summary
└── README.md                           # This file
```

---

## Key Concepts

### 1. Logistic Regression
Logistic Regression is a **linear classification algorithm** that models the probability of binary outcomes:

**Mathematical Foundation:**
- Linear combination: `z = w·x + b`
- Sigmoid transformation: `σ(z) = 1 / (1 + e^(-z))`
- Predicted probability: `P(y=1|x) = σ(z)`
- Decision rule: If P > threshold, predict class 1; otherwise class 0

**Advantages:**
- Interpretable coefficients
- Probabilistic predictions
- Efficient training and inference
- Well-calibrated probabilities

### 2. Sigmoid Function
The sigmoid function is the **core of logistic regression**:

```
σ(x) = 1 / (1 + e^(-x))
```

**Properties:**
- Maps any real number to [0, 1]
- Smooth and differentiable
- σ(0) = 0.5 (decision boundary)
- σ(x) approaches 1 as x → ∞
- σ(x) approaches 0 as x → -∞

The sigmoid function provides the probabilistic interpretation that makes logistic regression powerful for classification tasks.

### 3. Threshold Tuning
By default, logistic regression uses a **threshold of 0.5** for classification:
- If P(y=1) ≥ 0.5, predict class 1
- If P(y=1) < 0.5, predict class 0

**Threshold tuning** allows adjusting this cutoff to optimize different metrics:
- **Lower thresholds** → Higher recall, lower precision (catch more positive cases)
- **Higher thresholds** → Lower recall, higher precision (fewer false positives)

---

## Project Implementation

### Step 1: Data Loading and Exploration
```python
df = pd.read_csv('data.csv')
# Explore shape, features, target distribution
```

### Step 2: Data Preprocessing
- Remove unnecessary columns (id, Unnamed: 32)
- Encode target: B → 0, M → 1
- Extract features (X) and target (y)

### Step 3: Train-Test Split (80-20)
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

### Step 4: Feature Standardization
```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

**Why standardize?**
- Logistic regression is sensitive to feature scaling
- Ensures all features contribute equally
- Improves convergence of optimization algorithms

### Step 5: Train Logistic Regression
```python
log_reg = LogisticRegression(max_iter=5000, random_state=42)
log_reg.fit(X_train_scaled, y_train)
```

### Step 6: Model Evaluation
**Confusion Matrix:**
```
         Predicted
Actual   Negative  Positive
Negative    TN        FP
Positive    FN        TP
```

**Performance Metrics:**
- **Accuracy** = (TP + TN) / Total
- **Precision** = TP / (TP + FP) - How many positive predictions were correct?
- **Recall** = TP / (TP + FN) - How many actual positives did we find?
- **F1-Score** = 2 × (Precision × Recall) / (Precision + Recall)
- **ROC-AUC** = Area under the Receiver Operating Characteristic curve

### Step 7: Threshold Tuning
Test different thresholds (0.1 to 0.95) and evaluate:
- Impact on accuracy, precision, recall, F1-score
- Identify optimal threshold balancing metrics
- In this project: **Optimal threshold = 0.25** (F1-score = 0.9762)

### Step 8: ROC-AUC Analysis
The **ROC curve** plots:
- X-axis: False Positive Rate = FP / (FP + TN)
- Y-axis: True Positive Rate = TP / (TP + FN)

**AUC Interpretation:**
- 0.50 → Random classifier
- 0.75 → Good classifier
- 0.90 → Excellent classifier
- 1.00 → Perfect classifier

---

## Model Results

### Default Threshold (0.5)
| Metric | Value |
|--------|-------|
| Training Accuracy | 0.9868 |
| Testing Accuracy | 0.9649 |
| Training AUC | 0.9976 |
| Testing AUC | 0.9960 |
| Precision | 0.9750 |
| Recall | 0.9286 |

### Confusion Matrix (Threshold=0.5)
```
         Predicted Benign  Predicted Malignant
Actual Benign    71                   1
Actual Malignant  3                  39
```

### Optimal Threshold (0.25)
| Metric | Value |
|--------|-------|
| Accuracy | 0.9825 |
| Precision | 0.9762 |
| Recall | 0.9762 |
| F1-Score | 0.9762 |

### Confusion Matrix (Threshold=0.25)
```
         Predicted Benign  Predicted Malignant
Actual Benign    71                   1
Actual Malignant  1                  41
```

**Key Insight**: The optimal threshold of 0.25 achieves better balance between precision and recall, reducing false negatives while maintaining precision.

---

## Visualizations

### 1. **Confusion Matrix** (confusion_matrix.png)
- Shows True Positives, True Negatives, False Positives, False Negatives
- Helps identify model error patterns
- At threshold 0.5: TN=71, FP=1, FN=3, TP=39

### 2. **ROC Curve** (roc_curve.png)
- Plots True Positive Rate vs False Positive Rate
- AUC = 0.9960 indicates excellent performance
- Diagonal line represents random classifier

### 3. **Threshold Tuning** (threshold_tuning.png)
- Shows how metrics change with different thresholds
- Optimal threshold at 0.25 maximizes F1-score
- Precision-recall trade-off visualization

### 4. **Sigmoid Function** (sigmoid_function.png)
- Illustrates the core mathematical function of logistic regression
- Maps linear outputs to probabilities [0, 1]
- Decision boundary at sigmoid(x) = 0.5

### 5. **Probability Distribution** (probability_distribution.png)
- Distribution of predicted probabilities for each class
- Clear separation between Benign and Malignant cases
- Indicates strong discriminative ability

### 6. **Performance Comparison** (performance_comparison.png)
- Side-by-side comparison of default (0.5) vs optimal (0.25) threshold
- Shows improvement in balanced metrics at optimal threshold

---

## How to Run

### Requirements
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Execution
```bash
python logistic_regression.py
```

### Output
- Printed evaluation metrics and results
- CSV file: `logistic_regression_results.csv`
- Console output with detailed analysis

---

## Interpretation Guide

### Understanding the Metrics

**Precision**: Of all cases we predicted as Malignant, how many actually were?
- High precision = Few false alarms
- In medical context: Reduces unnecessary treatments

**Recall**: Of all actual Malignant cases, how many did we find?
- High recall = Few missed diagnoses
- In medical context: Critical for catching cancers

**F1-Score**: Harmonic mean of precision and recall
- Balances both metrics
- Good for imbalanced or ambiguous use cases

**ROC-AUC**: Overall discrimination ability across all thresholds
- Robust to class imbalance
- Threshold-independent evaluation

---

## Key Findings

1. **Excellent Model Performance**
   - ROC-AUC = 0.9960 on test set
   - 96.49% accuracy on test set
   - Well-generalized model

2. **Optimal Threshold Selection**
   - Default threshold (0.5) not optimal for this application
   - Optimal threshold (0.25) balances precision-recall
   - 98.25% accuracy at optimal threshold

3. **Feature Standardization Importance**
   - Logistic regression coefficients depend on feature scale
   - StandardScaler ensures equal feature contribution
   - Improves model interpretability

4. **Clear Class Separation**
   - Benign and Malignant cases well-separated in probability space
   - Indicates features are highly predictive
   - Low error rate across all thresholds

---

## Threshold Tuning Trade-offs

| Threshold | Use Case | Advantage | Disadvantage |
|-----------|----------|-----------|--------------|
| 0.1-0.2 | High recall needed | Catches most positives | Many false positives |
| 0.25-0.3 | **Balanced** | Optimized F1-score | Medium false alarms |
| 0.5 | **Default** | Standard approach | May not be optimal |
| 0.7-0.9 | High precision needed | Few false positives | Misses some positives |

---

## Applications & Extensions

### Current Application
- Medical diagnosis support for tumor classification
- Non-invasive screening tool
- Probabilistic risk assessment

### Possible Extensions
1. **Feature Selection**: Identify most important features
2. **Cross-Validation**: Implement k-fold validation
3. **Regularization**: Add L1 (Lasso) or L2 (Ridge) regularization
4. **Hyperparameter Tuning**: Optimize regularization strength
5. **Ensemble Methods**: Combine with other classifiers
6. **Class Weights**: Handle class imbalance explicitly
7. **Feature Engineering**: Create new features from existing ones

---

## Mathematical Details

### Logistic Regression Cost Function
Binary Cross-Entropy Loss:
```
J(w) = -(1/m) Σ[y·log(ŷ) + (1-y)·log(1-ŷ)]
```

Where:
- m = number of samples
- y = actual label (0 or 1)
- ŷ = predicted probability

### Gradient Descent Update
```
w := w - α · ∇J(w)
```

Where:
- α = learning rate
- ∇J(w) = gradient of cost function

---

## Troubleshooting

### Issue: Low Model Performance
- **Solution**: Check feature scaling, ensure correct train-test split, verify data quality

### Issue: Overfitting
- **Solution**: Use L1/L2 regularization, reduce max_iter, increase penalty parameter

### Issue: Imbalanced Classes
- **Solution**: Use class_weight='balanced', adjust threshold, use stratified split

### Issue: Slow Training
- **Solution**: Reduce max_iter, normalize features, use smaller dataset for testing

---

## References

1. Logistic Regression: https://en.wikipedia.org/wiki/Logistic_regression
2. Sigmoid Function: https://en.wikipedia.org/wiki/Sigmoid_function
3. ROC Curve: https://en.wikipedia.org/wiki/Receiver_operating_characteristic
4. Scikit-learn Documentation: https://scikit-learn.org/
5. Breast Cancer Dataset: UCI Machine Learning Repository

---

## Author Notes

This project demonstrates fundamental concepts in binary classification:
- How logistic regression learns decision boundaries
- Importance of feature scaling in ML pipelines
- Trade-offs in threshold selection
- Comprehensive model evaluation beyond accuracy
- Real-world application in medical diagnostics

The excellent performance (96.49% accuracy, 0.9960 AUC) validates the predictive power of cell nucleus features for tumor classification.

---

## License

This project is provided for educational purposes.

---

**Created**: 2025 | **Dataset**: Breast Cancer Wisconsin (Diagnostic) | **Language**: Python 3.x
