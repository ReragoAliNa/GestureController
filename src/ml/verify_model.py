import pandas as pd
import numpy as np
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix
import pickle
import os
import sys

# Add project root to path
sys.path.append(os.getcwd())

def verify():
    data_path = 'models/gesture_data.csv'
    if not os.path.exists(data_path):
        print("Data file not found.")
        return

    print("Loading dataset...")
    df = pd.read_csv(data_path)
    
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    
    print(f"Dataset Shape: {X.shape}")
    print(f"Classes found: {np.unique(y)}")
    
    # 1. Cross Validation
    knn = KNeighborsClassifier(n_neighbors=3)
    scores = cross_val_score(knn, X, y, cv=5)
    print(f"\n5-Fold Cross Validation Accuracy: {scores.mean()*100:.2f}% (+/- {scores.std()*100:.2f}%)")
    
    # 2. Detailed Report
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["Slider", "Media", "Lock", "Mute", "Max"]))
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # 3. Save Verified Model
    print("\nSaving verified model to models/gesture_model_verified.pkl...")
    with open('models/gesture_model_verified.pkl', 'wb') as f:
        pickle.dump(knn, f)

if __name__ == "__main__":
    verify()
