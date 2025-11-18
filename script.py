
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

# Load the data
df = pd.read_csv('data.csv')

# Display basic info
print("Dataset shape:", df.shape)
print("\nFirst few rows:")
print(df.head())
print("\nData types:")
print(df.dtypes)
print("\nMissing values:")
print(df.isnull().sum().sum())
print("\nTarget distribution:")
print(df['diagnosis'].value_counts())
