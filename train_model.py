import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib
from utils.feature_extraction import FEATURE_VERSION
EXPECTED_FEATURE_VERSION = "mfcc_v1_40_3s"
if FEATURE_VERSION != EXPECTED_FEATURE_VERSION:
    raise RuntimeError(
        f"Feature version mismatch! Expected {EXPECTED_FEATURE_VERSION}, "
        f"but found {FEATURE_VERSION}. Update FEATURE_VERSION in feature_extraction.py or retrain carefully."
    )
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)
def load_data(x_path="X.npy", y_path="y.npy"):
    X = np.load(x_path)
    y = np.load(y_path)
    return X, y
def train_and_evaluate():
    X, y = load_data()
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded,
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    model = SVC(kernel="rbf", C=10, gamma="scale", probability=False)
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy:.4f}")
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))
    joblib.dump(model, os.path.join(MODEL_DIR, "emotion_model.pkl"))
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    joblib.dump(label_encoder, os.path.join(MODEL_DIR, "label_encoder.pkl"))
    with open(os.path.join(MODEL_DIR, "feature_version.txt"), "w") as f:
        f.write(FEATURE_VERSION)
    print("Model, scaler, label encoder, and feature version saved successfully in 'model/'.")
if __name__ == "__main__":
    train_and_evaluate()
