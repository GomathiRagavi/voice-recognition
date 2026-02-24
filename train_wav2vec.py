import os
import numpy as np
import torch
import librosa
import joblib

from transformers import Wav2Vec2Model
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# =========================
# Load Wav2Vec2 ONCE
# =========================
print("Loading Wav2Vec2 model...")
wav2vec = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
wav2vec.eval()

# =========================
# Feature Extraction
# =========================
def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=16000, mono=True)

    waveform = torch.tensor(audio).unsqueeze(0)

    with torch.no_grad():
        outputs = wav2vec(waveform)
        embedding = outputs.last_hidden_state.mean(dim=1)

    return embedding.squeeze().numpy()

# =========================
# Load Dataset
# =========================
def load_data():
    X = []
    y = []

    dataset_path = "dataset"  # change if needed

    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if file.endswith(".wav"):
                path = os.path.join(root, file)

                # RAVDESS gender logic
                actor_id = int(file.split("-")[-1].replace(".wav", ""))
                gender = 0 if actor_id <= 12 else 1  # 0=Male, 1=Female

                features = extract_features(path)

                X.append(features)
                y.append(gender)

    return np.array(X), np.array(y)

# =========================
# Train
# =========================
def train():
    print("Loading dataset...")
    X, y = load_data()

    print("Total samples:", len(y))
    print("Male samples:", sum(y == 0))
    print("Female samples:", sum(y == 1))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training model...")
    model = make_pipeline(
        StandardScaler(),
        SVC(probability=True, class_weight="balanced")
    )

    model.fit(X_train, y_train)

    acc = model.score(X_test, y_test)
    print("Validation Accuracy:", acc)

    joblib.dump(model, "gender_model.pkl")
    print("Model saved!")

if __name__ == "__main__":
    train()