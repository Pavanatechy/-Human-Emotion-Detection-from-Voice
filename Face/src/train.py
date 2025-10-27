import argparse
import os
from glob import glob
import numpy as np
from tqdm import tqdm

try:
    # When imported as package (python -m src.train)
    from .feature_extraction import extract_features
    from .model import train_and_evaluate, save_model
except Exception:
    # When run as script (python src/train.py)
    from feature_extraction import extract_features
    from model import train_and_evaluate, save_model


def collect_files(data_dir):
    labels = []
    paths = []
    # Expect subfolders for each label
    for label in sorted(os.listdir(data_dir)):
        full = os.path.join(data_dir, label)
        if not os.path.isdir(full):
            continue
        for ext in ("wav", "flac", "mp3"):
            for p in glob(os.path.join(full, f"*.{ext}")):
                paths.append(p)
                labels.append(label)
    return paths, labels


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True, help="Path to dataset root (subfolders per label)")
    p.add_argument("--model_out", required=True, help="Where to save trained model (joblib)")
    p.add_argument("--n_estimators", type=int, default=100)
    args = p.parse_args()

    paths, labels = collect_files(args.data_dir)
    if len(paths) == 0:
        raise SystemExit("No audio files found. Ensure dataset is arranged as dataset/<label>/*.wav")

    print(f"Found {len(paths)} files across {len(set(labels))} labels")

    X = []
    for path in tqdm(paths, desc="Extracting features"):
        try:
            X.append(extract_features(path))
        except Exception as e:
            print(f"Skipping {path}: {e}")

    X = np.vstack(X)
    # Convert labels to integer classes
    unique = sorted(set(labels))
    label_to_int = {l: i for i, l in enumerate(unique)}
    y = np.array([label_to_int[l] for l in labels])

    clf, acc, report = train_and_evaluate(X, y, n_estimators=args.n_estimators)
    print(f"Test accuracy: {acc:.4f}")
    print(report)

    # Save model and label mapping
    save_model({"clf": clf, "labels": unique}, args.model_out)
    print(f"Saved model to {args.model_out}")


if __name__ == "__main__":
    main()
