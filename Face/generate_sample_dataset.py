"""Generate a tiny toy dataset of WAV files for quick testing/training.

Creates `dataset/<label>/*.wav` files. Each label uses a different base
frequency and simple variations so the feature extractor can pick up differences.
"""
import os
import numpy as np
import soundfile as sf

OUT = 'dataset'
sr = 22050
duration = 1.5
labels = {
    'neutral': 440.0,
    'happy': 660.0,
    'sad': 220.0,
    'angry': 880.0,
}

os.makedirs(OUT, exist_ok=True)

np.random.seed(42)
for label, freq in labels.items():
    d = os.path.join(OUT, label)
    os.makedirs(d, exist_ok=True)
    for i in range(1, 5):
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        # base sine
        y = 0.5 * np.sin(2 * np.pi * freq * t + np.random.rand() * 2 * np.pi)
        # small vibrato or modulation per class
        if label == 'happy':
            y *= 0.9 + 0.1 * np.sin(2 * np.pi * 5 * t)
            y += 0.02 * np.random.randn(len(t))
        elif label == 'sad':
            y *= 0.7
            y += 0.01 * np.random.randn(len(t))
        elif label == 'angry':
            y *= 1.0
            y += 0.08 * np.random.randn(len(t))
            # add a higher harmonic
            y += 0.15 * np.sin(2 * np.pi * (freq * 2) * t)
        else:
            y += 0.005 * np.random.randn(len(t))

        path = os.path.join(d, f'{label}_{i}.wav')
        sf.write(path, y, sr)
        print('Wrote', path)

print('\nSample dataset created in ./dataset (4 files per label).')
