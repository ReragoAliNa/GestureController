import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
import pickle
import os
import csv

class GestureClassifier:
    def __init__(self, data_file='models/gesture_data.csv', model_file='models/gesture_model.pkl'):
        self.data_file = data_file
        self.model_file = model_file
        self.model = None
        self.labels = {
            0: "Negative",
            1: "Slider",   # Index Up
            2: "PlayPause", # Peace
            3: "Lock",     # Rock
            4: "Mute",     # Fist
            5: "MaxVol"    # Open Hand
        }
        self.load_model()

    def process_landmarks(self, lm_list, img_shape=(640, 480)):
        """
        Convert raw landmark list [[id, x, y], ...] to a feature vector.
        Features:
        1. 42 Relative Coordinates (Hand Shape) - Center-invariant
        2. 2 Context Features (Hand Position) - Where is the hand?
           - Normalized X position of Middle Finger MCP (Palm Center)
           - Normalized Y position of Middle Finger MCP
        This allows the model to learn context: "Index Up" on Left = Slider, "Index Up" elsewhere = Idle.
        """
        if not lm_list:
            return []
        
        # 1. Shape Features (Relative to Wrist)
        coords = np.array([[lm[1], lm[2]] for lm in lm_list])
        base_x, base_y = coords[0][0], coords[0][1] # Wrist
        
        rel_coords = coords.copy()
        rel_coords[:, 0] -= base_x
        rel_coords[:, 1] -= base_y
        
        # Scale shape features
        max_val = np.max(np.abs(rel_coords))
        if max_val > 0:
            rel_coords = rel_coords / max_val
            
        shape_feats = rel_coords.flatten().tolist()
        
        # 2. Context Features (Absolute Position Normalized)
        # Using Point 9 (Middle Finger MCP) as stable center of hand
        palm_x = lm_list[9][1]
        palm_y = lm_list[9][2]
        
        w, h = img_shape
        norm_palm_x = palm_x / w
        norm_palm_y = palm_y / h
        
        # Combine: Shape + Context
        return shape_feats + [norm_palm_x, norm_palm_y]

    def log_data(self, lm_list, label_id, img_shape=(640, 480)):
        """
        Append a new sample to the CSV file.
        """
        features = self.process_landmarks(lm_list, img_shape)
        if not features:
            return
            
        # Check if file exists to write header
        file_exists = os.path.isfile(self.data_file)
        
        with open(self.data_file, 'a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                header = [f"p{i}_{axis}" for i in range(21) for axis in ['x', 'y']] + ['label']
                writer.writerow(header)
            
            writer.writerow(features + [label_id])
            
        print(f"Logged gesture: {self.labels.get(label_id, label_id)}")

    def train(self):
        """
        Train the KNN model using data from the CSV.
        """
        if not os.path.exists(self.data_file):
            print("No data found to train.")
            return False
            
        df = pd.read_csv(self.data_file)
        if len(df) < 5:
            print("Not enough data to train.")
            return False
            
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values
        
        # Use KNN
        self.model = KNeighborsClassifier(n_neighbors=3)
        self.model.fit(X, y)
        
        with open(self.model_file, 'wb') as f:
            pickle.dump(self.model, f)
            
        print("Model trained and saved Successfully!")
        return True

    def load_model(self):
        if os.path.exists(self.model_file):
            try:
                with open(self.model_file, 'rb') as f:
                    self.model = pickle.load(f)
                print("ML Model loaded.")
            except Exception as e:
                print(f"Error loading model: {e}")

    def predict(self, lm_list, img_shape=(640, 480)):
        if self.model is None:
            return "Unknown", 0.0
            
        features = self.process_landmarks(lm_list, img_shape)
        features = np.array([features])
        
        # Get Probabilities
        probs = self.model.predict_proba(features)[0]
        max_prob = np.max(probs)
        prediction_idx = np.argmax(probs)
        prediction = self.model.classes_[prediction_idx]
        
        label_name = self.labels.get(prediction, "Unknown")
        return label_name, max_prob
