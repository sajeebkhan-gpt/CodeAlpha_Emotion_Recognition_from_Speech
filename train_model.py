import os
import librosa
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


# Emotion label mapping
emotion_labels = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fear",
    "07": "disgust",
    "08": "surprised"
}


# Extract MFCC features
def extract_features(file_path):
    try:
        audio, sample_rate = librosa.load(file_path, duration=3, offset=0.5)

        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sample_rate,
            n_mfcc=40
        )

        mfcc_scaled = np.mean(mfcc.T, axis=0)

        return mfcc_scaled

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None


# Lists for data
features = []
emotions = []


# Dataset path
dataset_path = "dataset"


# Read dataset
for actor_folder in os.listdir(dataset_path):

    actor_path = os.path.join(dataset_path, actor_folder)

    if os.path.isdir(actor_path):

        for file_name in os.listdir(actor_path):

            if file_name.endswith(".wav"):

                file_path = os.path.join(actor_path, file_name)

                # Extract emotion code
                parts = file_name.split("-")
                emotion_code = parts[2]

                emotion = emotion_labels.get(emotion_code)

                if emotion:

                    feature = extract_features(file_path)

                    if feature is not None:
                        features.append(feature)
                        emotions.append(emotion)


# Convert to arrays
X = np.array(features)
y = np.array(emotions)

print("Feature shape:", X.shape)
print("Emotion labels shape:", y.shape)

# Encode labels
label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# Classification report
print("\nClassification Report:\n")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_
    )
)

# Save model and encoder
joblib.dump(model, "emotion_model.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")

print("\nModel saved successfully!")
print("Saved: emotion_model.pkl")
print("Saved: label_encoder.pkl")