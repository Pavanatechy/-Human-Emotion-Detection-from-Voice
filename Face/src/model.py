import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
import numpy as np


def train_model(X, y, n_estimators=100, random_state=42):
    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    clf.fit(X, y)
    return clf


def save_model(clf, path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    joblib.dump(clf, path)


def load_model(path):
    return joblib.load(path)


def evaluate(clf, X, y):
    preds = clf.predict(X)
    acc = accuracy_score(y, preds)
    report = classification_report(y, preds)
    return acc, report


def train_and_evaluate(X, y, test_size=0.2, **kwargs):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=42)
    clf = train_model(X_train, y_train, **kwargs)
    acc, report = evaluate(clf, X_test, y_test)
    return clf, acc, report
