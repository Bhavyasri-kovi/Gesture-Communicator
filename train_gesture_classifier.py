import os
import csv
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib

DATA_DIR = "gesture_data"
MODEL_PATH = "gesture_model.pkl"

def load_data():
    X = []
    y = []

    for folder in os.listdir(DATA_DIR):
        folder_path = os.path.join(DATA_DIR, folder)
        if not os.path.isdir(folder_path):
            continue

        csv_files = [f for f in os.listdir(folder_path) if f.endswith(".csv")]

        for csv_file in csv_files:
            file_path = os.path.join(folder_path, csv_file)

            with open(file_path, "r") as f:
                reader = csv.reader(f)
                header = next(reader)

                for row in reader:
                    values = list(map(float, row[:-1]))
                    label = row[-1]

                    X.append(values)
                    y.append(label)

    return np.array(X), np.array(y)

def train_model():
    print("📥 Loading data...")
    X, y = load_data()

    print(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features")

    print("🧠 Training Random Forest classifier...")
    model = RandomForestClassifier(n_estimators=250, random_state=42)
    model.fit(X, y)

    print(f"💾 Saving model to {MODEL_PATH}")
    joblib.dump(model, MODEL_PATH)

    print("🎉 Training completed successfully!")

if __name__ == "__main__":
    train_model()
