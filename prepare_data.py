import os
import numpy as np
from utils.feature_extraction import extract_features
EMOTION_MAP = {
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear"
}
DATASET_PATH = "data/ravdess"
X, y = [], []
def build_dataset(dataset_path: str) -> None:
    global X, y
    for actor_folder in os.listdir(dataset_path):
        actor_path = os.path.join(dataset_path, actor_folder)
        if not os.path.isdir(actor_path):
            continue
        for file_name in os.listdir(actor_path):
            if not file_name.lower().endswith(".wav"):
                continue
            parts = file_name.split("-")
            if len(parts) < 3:
                continue
            emotion_code = parts[2]
            if emotion_code not in EMOTION_MAP:
                continue
            file_path = os.path.join(actor_path, file_name)
            features = extract_features(file_path)
            X.append(features)
            y.append(EMOTION_MAP[emotion_code])
    print("Features extracted:", len(X))
    X_array = np.array(X)
    y_array = np.array(y)
    np.save("X.npy", X_array)
    np.save("y.npy", y_array)
    print("Data saved successfully! (X.npy, y.npy)")
if __name__ == "__main__":
    build_dataset(DATASET_PATH)