import streamlit as st
import librosa
import numpy as np
import pandas as pd
import joblib
import soundfile as sf
import tempfile

# Load model and label encoder
model = joblib.load("emotion_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# Page configuration
st.set_page_config(
    page_title="Emotion Recognition from Speech",
    page_icon="🎙️",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>

/* Background */
.stApp {
    background-color: #f8fafc;
}

/* Header */
.header-box {
    background: linear-gradient(135deg, #2563eb, #7c3aed);
    padding: 35px;
    border-radius: 22px;
    color: white;
    text-align: center;
    margin-bottom: 25px;
    box-shadow: 0 10px 25px rgba(0,0,0,0.15);
}

.header-box h1 {
    font-size: 42px;
    font-weight: 800;
    margin-bottom: 10px;
    color: white;
}

.header-box p {
    font-size: 17px;
    color: #e0e7ff;
}

/* Info Box */
.info-box {
    background-color: #111827;
    padding: 22px;
    border-radius: 18px;
    color: #f9fafb;
    margin-bottom: 22px;
    border-left: 7px solid #3b82f6;
}

/* Result Box */
.result-box {
    background-color: #064e3b;
    padding: 28px;
    border-radius: 20px;
    color: #d1fae5;
    margin-top: 25px;
    border-left: 8px solid #10b981;
    text-align: center;
}

/* Footer */
.footer {
    text-align: center;
    color: #6b7280;
    margin-top: 40px;
    font-size: 14px;
}

/* Button */
.stButton > button {
    height: 50px;
    font-size: 17px;
    font-weight: 700;
    border-radius: 12px;
}

</style>
""", unsafe_allow_html=True)


# Feature extraction
def extract_features(file_path):

    audio, sample_rate = librosa.load(
        file_path,
        duration=3,
        offset=0.5
    )

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=40
    )

    mfcc_scaled = np.mean(mfcc.T, axis=0)

    return mfcc_scaled.reshape(1, -1)


# Header
st.markdown("""
<div class="header-box">
    <h1>🎙️ Emotion Recognition from Speech</h1>
    <p>Speech Emotion Detection using Machine Learning</p>
</div>
""", unsafe_allow_html=True)

# Info
st.markdown("""
<div class="info-box">
Upload a speech audio file (.wav) and the system will predict the emotion from the voice using machine learning and MFCC audio features.
</div>
""", unsafe_allow_html=True)

# Upload audio
st.markdown("## Upload Audio File")

uploaded_file = st.file_uploader(
    "Choose a WAV audio file",
    type=["wav"]
)

if uploaded_file is not None:

    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio:
        temp_audio.write(uploaded_file.read())
        temp_audio_path = temp_audio.name

    # Audio player
    st.markdown("### Uploaded Audio")
    st.audio(temp_audio_path)

    if st.button("Predict Emotion", use_container_width=True):

        # Extract features
        features = extract_features(temp_audio_path)

        # Predict
        prediction = model.predict(features)

        # Prediction probability
        probabilities = model.predict_proba(features)

        # Decode label
        predicted_emotion = label_encoder.inverse_transform(prediction)[0]

        # Confidence
        confidence = np.max(probabilities) * 100

        # Result
        st.markdown(f"""
        <div class="result-box">
            <h2>Predicted Emotion: {predicted_emotion.upper()}</h2>
            <h3>Prediction Confidence: {confidence:.2f}%</h3>
        </div>
        """, unsafe_allow_html=True)

        # Probability chart
        st.markdown("## Emotion Probabilities")

        emotion_df = pd.DataFrame({
            "Emotion": label_encoder.classes_,
            "Probability": probabilities[0]
        })

        st.bar_chart(
            emotion_df,
            x="Emotion",
            y="Probability"
        )

else:
    st.info("Please upload a WAV audio file.")

# Footer
st.markdown("""
<div class="footer">
    Developed by Sajeeb Khan | CodeAlpha Machine Learning Internship
</div>
""", unsafe_allow_html=True)