import os
import librosa
import numpy as np
import pandas as pd
audio_path = "data/ravdess/audio"
n_mfcc = 40
emotion_dict = {
    '01': 'neutral',
    '02': 'calm',
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}
def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=None)
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    return np.mean(mfccs.T, axis=0)
X = []
y = []
for actor_folder in os.listdir(audio_path):
    actor_path = os.path.join(audio_path, actor_folder)
    if not os.path.isdir(actor_path):
        continue
    for file in os.listdir(actor_path):
        if file.endswith(".wav"):
            file_path = os.path.join(actor_path, file)
            emotion_code = file.split('-')[2]
            emotion = emotion_dict.get(emotion_code)
            if emotion:
                try:
                    features = extract_features(file_path)
                    X.append(features)
                    y.append(emotion)
                except Exception as e:
                    print("Error processing:", file_path)

X = np.array(X)
y = np.array(y)
df = pd.DataFrame(X)
df['emotion'] = y
df.to_csv("features.csv", index=False)
print("Feature extraction completed! CSV saved as 'features.csv'")
print("Total samples:", len(y))
np.save("X.npy", X)
np.save("y.npy", y)
print("NumPy files saved as X.npy and y.npy")
print("Feature shape:", X.shape)
print("Label shape:", y.shape)
print("Unique emotions:", np.unique(y))

