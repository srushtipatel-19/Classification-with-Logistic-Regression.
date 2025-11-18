
# Data preprocessing
df_clean = df.drop(['id', 'Unnamed: 32'], axis=1)

# Encode target variable (B=0, M=1)
df_clean['diagnosis'] = df_clean['diagnosis'].map({'B': 0, 'M': 1})

# Separate features and target
X = df_clean.drop('diagnosis', axis=1)
y = df_clean['diagnosis']

# Train-test split (80-20)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                      random_state=42, stratify=y)

# Standardize features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Training set size: {X_train_scaled.shape}")
print(f"Testing set size: {X_test_scaled.shape}")
print(f"Training set class distribution:\nB (0): {(y_train == 0).sum()}, M (1): {(y_train == 1).sum()}")
print(f"Testing set class distribution:\nB (0): {(y_test == 0).sum()}, M (1): {(y_test == 1).sum()}")

# Fit Logistic Regression model
log_reg = LogisticRegression(max_iter=5000, random_state=42)
log_reg.fit(X_train_scaled, y_train)

# Make predictions
y_train_pred = log_reg.predict(X_train_scaled)
y_test_pred = log_reg.predict(X_test_scaled)

# Predict probabilities
y_train_proba = log_reg.predict_proba(X_train_scaled)[:, 1]
y_test_proba = log_reg.predict_proba(X_test_scaled)[:, 1]

# Model performance metrics
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)
train_auc = roc_auc_score(y_train, y_train_proba)
test_auc = roc_auc_score(y_test, y_test_proba)

print(f"\n--- Model Performance (Default Threshold=0.5) ---")
print(f"Training Accuracy: {train_accuracy:.4f}")
print(f"Testing Accuracy: {test_accuracy:.4f}")
print(f"Training ROC-AUC: {train_auc:.4f}")
print(f"Testing ROC-AUC: {test_auc:.4f}")

# Confusion matrix for test set
cm = confusion_matrix(y_test, y_test_pred)
print(f"\nConfusion Matrix (Test Set):")
print(cm)

# Precision and Recall
precision = precision_score(y_test, y_test_pred)
recall = recall_score(y_test, y_test_pred)
print(f"\nPrecision (Test): {precision:.4f}")
print(f"Recall (Test): {recall:.4f}")

# Classification report
print(f"\nClassification Report (Test Set):")
print(classification_report(y_test, y_test_pred, target_names=['Benign (0)', 'Malignant (1)']))
