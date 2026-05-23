# Emotion Recognition from Speech

## CodeAlpha Machine Learning Internship

This project is completed as part of the **CodeAlpha Machine Learning Internship**.

## Project Overview

The **Emotion Recognition from Speech** project is a machine learning-based speech emotion detection system that predicts human emotions from voice recordings.

The system analyzes speech audio using MFCC (Mel Frequency Cepstral Coefficients) audio features and predicts emotions such as angry, calm, disgust, fear, happy, neutral, sad, and surprised.

A Streamlit web application is developed where users can upload a speech audio file and receive emotion predictions with confidence scores and probability visualization.

## Objective

The main objective of this project is to build a machine learning system capable of recognizing emotions from speech audio using audio feature extraction and classification techniques.

## Dataset

This project uses the **RAVDESS Emotional Speech Audio Dataset**.

The dataset contains emotional speech recordings from multiple actors.

### Supported Emotions

| Emotion Code | Emotion |
|---|---|
| 01 | Neutral |
| 02 | Calm |
| 03 | Happy |
| 04 | Sad |
| 05 | Angry |
| 06 | Fear |
| 07 | Disgust |
| 08 | Surprised |

### Dataset Structure

```text
dataset/
├── Actor_01
├── Actor_02
├── Actor_03
...
```

Each folder contains `.wav` audio files.

## Audio Feature Extraction

This project uses **MFCC (Mel Frequency Cepstral Coefficients)** features for speech analysis.

### Feature Extraction Steps

1. Load audio file
2. Extract MFCC features
3. Compute mean MFCC values
4. Use extracted features for emotion classification

## Machine Learning Model

The following machine learning model is used:

- Random Forest Classifier

### Model Performance

| Metric | Result |
|---|---:|
| Accuracy | 61.11% |

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Librosa
- Streamlit
- Joblib
- SoundFile

## Features

- Upload WAV audio files
- Speech emotion prediction
- Confidence score display
- Emotion probability visualization
- Interactive Streamlit interface
- Audio playback support
- MFCC-based feature extraction

## Project Workflow

1. Load RAVDESS dataset
2. Extract emotion labels from filenames
3. Extract MFCC audio features
4. Prepare training dataset
5. Encode emotion labels
6. Train Random Forest model
7. Evaluate model performance
8. Save trained model
9. Build Streamlit web application
10. Predict emotions from uploaded speech

## Project Structure

```text
CodeAlpha_Emotion_Recognition_from_Speech/
│
├── dataset/
│
├── screenshots/
│   ├── app_home.png
│   └── prediction_result.png
│
├── app.py
├── train_model.py
├── emotion_model.pkl
├── label_encoder.pkl
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

## Dataset Note

The dataset files are not included in this repository due to file size considerations.

Please download the **RAVDESS Emotional Speech Audio Dataset** and place the actor folders inside the `dataset/` directory.

After placing the dataset files, run:

```bash
python train_model.py
```

This will generate:

```text
emotion_model.pkl
label_encoder.pkl
```

## How to Run the Project

### 1. Clone the Repository

```bash
git clone your-repository-link
```

### 2. Navigate to the Project Folder

```bash
cd CodeAlpha_Emotion_Recognition_from_Speech
```

### 3. Create Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

For Windows PowerShell:

```bash
venv\Scripts\Activate
```

If activation is blocked, run:

```bash
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Then activate again:

```bash
venv\Scripts\Activate
```

### 5. Install Requirements

```bash
pip install -r requirements.txt
```

### 6. Train the Model

```bash
python train_model.py
```

### 7. Run the Streamlit App

```bash
python -m streamlit run app.py
```

## Screenshots

### App Home Page

The home page allows users to upload speech audio files for emotion prediction.

![App Home](screenshots/app_home.png)

### Prediction Result

The system predicts the speech emotion and displays confidence scores with probability visualization.

![Prediction Result](screenshots/prediction_result.png)

## Important Note

This project is for educational purposes only. Emotion prediction results may vary depending on voice quality, speaking style, background noise, and audio duration.

## Author

**Sajeeb Khan**

