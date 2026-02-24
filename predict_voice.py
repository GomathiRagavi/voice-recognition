import torch
import librosa
import joblib
import numpy as np
from transformers import Wav2Vec2Model

# Load wav2vec
print("Loading Wav2Vec2 model...")
wav2vec = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base")
wav2vec.eval()

# Load trained classifier
model = joblib.load("gender_model.pkl")

def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=16000, mono=True)
    audio, sr = librosa.load(file_path, sr=16000, mono=True)
    print("Duration (seconds):", len(audio)/16000)
    waveform = torch.tensor(audio).unsqueeze(0)

    with torch.no_grad():
        outputs = wav2vec(waveform)
        embedding = outputs.last_hidden_state.mean(dim=1)

    return embedding.squeeze().numpy()

# ===== Predict =====
file_path = input("Enter path: ")

features = extract_features(file_path)

proba = model.predict_proba([features])[0]
prediction = model.predict([features])[0]

print("Male probability:", proba[0])
print("Female probability:", proba[1])

if prediction == 0:
    print("Prediction: Male")
else:
    print("Prediction: Female")