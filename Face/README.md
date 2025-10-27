# Voice Emotion Detection (Python)

Small starter project to extract audio features (MFCCs) and train a classifier to detect human emotion from voice.

Overview
- Extracts features (MFCC + deltas + spectral) from WAV files.
- Trains a RandomForest classifier and saves the model.
- Provides a `predict.py` to run inference on a single audio file.

Dataset
You should download an emotion speech dataset (for example RAVDESS or CREMA-D) and arrange it like:

dataset/
  emotion_1/
    file1.wav
    file2.wav
  emotion_2/
    file3.wav

Replace `emotion_1` etc with labels like `neutral`, `happy`, `sad`, `angry`, etc.

Quick start
1. Create and activate a Python 3.8+ virtual environment.
2. Install dependencies:

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt
```

3. Train (example):

```powershell
python src/train.py --data_dir dataset --model_out model.joblib --n_estimators 200
```

4. Predict:

```powershell
python src/predict.py --model model.joblib --file some.wav
```

Files
- `src/feature_extraction.py` - feature extraction utilities
- `src/model.py` - training and evaluation helpers
- `src/train.py` - CLI to train a model
- `src/predict.py` - CLI to run inference on a wav file
- `requirements.txt` - dependencies

Notes
- This is a starter baseline. For production or better accuracy, consider data augmentation, deep learning (CNN/RNN/transformers), speaker normalization, and hyperparameter tuning.
