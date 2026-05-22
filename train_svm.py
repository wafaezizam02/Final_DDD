import pandas as pd
import numpy as np
from sklearn import svm
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import os

# ==========================================================
# 1. HELPER FUNCTION: DATA BALANCING (DOWNSAMPLING)
# ==========================================================
def balance_dataset(df, dataset_name="Dataset"):
    """
    Identifies the minority class and downsamples other classes to match.
    """
    print(f"\n--- Balancing {dataset_name} ---")
    
    # Check current distribution
    counts = df['label'].value_counts().sort_index()
    print("Original Distribution:")
    for label, count in counts.items():
        name = ['Alert', 'Yawning', 'Drowsy/Nodding'][label]
        print(f"  Class {label} ({name}): {count} samples")

    # Find the count of the smallest category
    min_count = counts.min()
    
    if min_count == 0:
        print(f"ERROR: One of the categories in {dataset_name} has 0 samples!")
        return df

    # Randomly sample each group to match min_count
    balanced_df = df.groupby('label').apply(
        lambda x: x.sample(n=min_count, random_state=42)
    ).reset_index(drop=True)
    
    # Shuffle the final result so the SVM doesn't see labels in blocks
    balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"Successfully balanced to {min_count} samples per category.")
    return balanced_df

# ==========================================================
# 2. LOAD DATASET
# ==========================================================
print("--- Loading Datasets ---")
train_path = 'processed_features/train_set.csv'
test_path = 'processed_features/test_set.csv'

if not os.path.exists(train_path) or not os.path.exists(test_path):
    print("ERROR: CSV files not found in 'processed_features/' folder.")
    exit()

# Load raw data
train_df_raw = pd.read_csv(train_path)
test_df_raw = pd.read_csv(test_path)

# Apply Balancing Logic
train_data = balance_dataset(train_df_raw, "Training Set")
test_data = balance_dataset(test_df_raw, "Test Set")

# Separate features (X) and target labels (y)
# Using EAR, MAR, and your relative Pitch feature
X_train = train_data[['ear', 'mar', 'pitch']]
y_train = train_data['label']

X_test = test_data[['ear', 'mar', 'pitch']]
y_test = test_data['label']

# ==========================================================
# 3. DATA PREPROCESSING (SCALING)
# ==========================================================
# Standardizing features is critical for SVM RBF performance
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================================
# 4. TRAIN SVM MODEL
# ==========================================================
print("\nTraining SVM Model with RBF Kernel...")
# C=1.0: Regularization parameter
# gamma='scale': Kernel coefficient
# probability=True: Allows use of predict_proba() for confidence levels later
model = svm.SVC(kernel='rbf', C=1.0, gamma='scale', probability=True)
model.fit(X_train_scaled, y_train)

# ==========================================================
# 5. COMPREHENSIVE EVALUATION
# ==========================================================
y_train_pred = model.predict(X_train_scaled)
y_test_pred = model.predict(X_test_scaled)

train_acc = accuracy_score(y_train, y_train_pred) * 100
test_acc = accuracy_score(y_test, y_test_pred) * 100

print("\n" + "="*45)
print("              RESULTS SUMMARY")
print("="*45)
print(f"Training Accuracy: {train_acc:.2f}%")
print(f"Testing Accuracy:  {test_acc:.2f}%")
print("-" * 45)

# Confusion Matrix for the Test Set
print("\nConfusion Matrix (Test Set):")
print(confusion_matrix(y_test, y_test_pred))

# Detailed Metrics
print("\nDetailed Classification Report:")
target_names = ['Alert (0)', 'Yawning (1)', 'Drowsy/Nodding (2)']
print(classification_report(y_test, y_test_pred, target_names=target_names))

# ==========================================================
# 6. SAVE MODEL AND SCALER
# ==========================================================
os.makedirs('models', exist_ok=True)
model_file = 'models/drowsiness_svm_model.pkl'
scaler_file = 'models/scaler.pkl'

joblib.dump(model, model_file)
joblib.dump(scaler, scaler_file)

print("="*45)
print(f"SUCCESS: Balanced model saved as '{model_file}'")
print(f"SUCCESS: Scaler saved as '{scaler_file}'")
print("="*45)

#training svm lepas dah balance csv 