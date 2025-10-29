# model_trainer.py
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import os
import sys

# --- Configuration ---
DATA_FILE = 'disease_data.csv'
MODEL_DIR = 'model'
MODEL_FILE = os.path.join(MODEL_DIR, 'trained_model.pkl')
SYMPTOM_LIST_FILE = os.path.join(MODEL_DIR, 'symptom_columns.txt')
TARGET_ENCODER_FILE = os.path.join(MODEL_DIR, 'disease_encoder.pkl')

def train_and_save_model():
    print("--- Starting Model Training ---")
    try:
        df = pd.read_csv(DATA_FILE)
    except FileNotFoundError:
        print(f"❌ ERROR: The file '{DATA_FILE}' was not found. Place your CSV dataset here.")
        sys.exit(1)

    # --- 1. Identify Features (X) and Target (y) ---
    TARGET_COLUMN = 'diseases'
    X_columns = [col for col in df.columns if col != TARGET_COLUMN]
    X = df[X_columns]
    y = df[TARGET_COLUMN]

    # --- 2. Encode the Target Variable (Diseases) ---
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # --- 3. Train the Model ---
    print(f"Training Decision Tree Classifier on {len(X_columns)} symptoms and {len(le.classes_)} diseases...")
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X, y_encoded)
    
    # --- 4. Save Artifacts ---
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    joblib.dump(model, MODEL_FILE)
    print(f"✅ Model saved to {MODEL_FILE}")

    with open(SYMPTOM_LIST_FILE, 'w') as f:
        for symptom in X_columns:
            f.write(f"{symptom}\n")
    print(f"✅ Symptom list saved to {SYMPTOM_LIST_FILE}")

    joblib.dump(le, TARGET_ENCODER_FILE)
    print(f"✅ Disease LabelEncoder saved to {TARGET_ENCODER_FILE}")

    print("--- Training complete. ---")

if __name__ == '__main__':
    train_and_save_model()