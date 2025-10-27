import argparse
try:
    from .feature_extraction import extract_features
    from .model import load_model
except Exception:
    from feature_extraction import extract_features
    from model import load_model
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Path to saved model (joblib)")
    p.add_argument("--file", required=True, help="Audio file to predict")
    args = p.parse_args()

    obj = load_model(args.model)
    # Backwards: model could be dict (clf+labels) or raw estimator
    if isinstance(obj, dict):
        clf = obj["clf"]
        labels = obj["labels"]
    else:
        clf = obj
        labels = None

    feat = extract_features(args.file)
    pred = clf.predict(feat.reshape(1, -1))[0]
    probs = None
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(feat.reshape(1, -1))[0]

    if labels:
        label = labels[pred]
    else:
        label = str(pred)

    print(f"Predicted: {label}")
    if probs is not None and labels:
        for l, pscore in zip(labels, probs):
            print(f"  {l}: {pscore:.3f}")


if __name__ == "__main__":
    main()
