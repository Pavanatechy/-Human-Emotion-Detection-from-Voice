import numpy as np
import librosa


def extract_features(path, sr=22050, n_mfcc=13, hop_length=512):
    """Load an audio file and extract aggregated MFCC features.

    Returns a 1D numpy array with mean+std for MFCCs and deltas.
    """
    y, _ = librosa.load(path, sr=sr)
    if y.size == 0:
        raise ValueError(f"Empty audio: {path}")

    # Trim silence
    y, _ = librosa.effects.trim(y)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc, hop_length=hop_length)
    mfcc_delta = librosa.feature.delta(mfcc)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)

    # Aggregate statistics: mean and std across time for each coefficient
    features = []
    for arr in (mfcc, mfcc_delta, mfcc_delta2):
        mean = np.mean(arr, axis=1)
        std = np.std(arr, axis=1)
        features.append(mean)
        features.append(std)

    return np.concatenate(features)


def batch_extract(paths, **kwargs):
    X = []
    for p in paths:
        X.append(extract_features(p, **kwargs))
    return np.vstack(X)
