import os
import librosa
import numpy as np
import joblib

# Load trained components
model = joblib.load("models/emotion_model.pkl")
scaler = joblib.load("models/scaler.pkl")
label_encoder = joblib.load("models/label_encoder.pkl")

def extract_features(file_path):
    y, sr = librosa.load(file_path, duration=3, offset=0.5)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    return np.mean(mfcc.T, axis=0)

# Auto-detect audio file
AUDIO_DIR = "data/ravdess/audio"

audio_file = None
for root, _, files in os.walk(AUDIO_DIR):
    for file in files:
        if file.lower().endswith(".wav"):
            audio_file = os.path.join(root, file)
            break
    if audio_file:
        break

if audio_file is None:
    raise FileNotFoundError("No WAV file found in data/ravdess/audio")

print("Using audio file:", audio_file)

features = extract_features(audio_file)
features = scaler.transform([features])

prediction = model.predict(features)
emotion = label_encoder.inverse_transform(prediction)

print("Predicted Emotion:", emotion[0])
