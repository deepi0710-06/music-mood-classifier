"""
train_model.py
--------------
Trains a RandomForest classifier to predict a song's mood from its
audio features, and saves the trained model + label encoder to disk.

Usage:
    python src/train_model.py --data data/sample_tracks.csv --out models/mood_model.pkl
"""

import argparse
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from mood_utils import label_dataframe

FEATURE_COLUMNS = [
    "danceability",
    "energy",
    "valence",
    "tempo",
    "acousticness",
    "instrumentalness",
    "liveness",
    "speechiness",
    "loudness",
]


def load_and_prepare(data_path: str) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    df = label_dataframe(df)  # adds 'mood' column
    return df


def train(data_path: str, model_out: str, test_size: float = 0.2, seed: int = 42):
    df = load_and_prepare(data_path)

    X = df[FEATURE_COLUMNS]
    y = df["mood"]

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=seed, stratify=y_encoded
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        random_state=seed,
        class_weight="balanced",
    )
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    print("=== Classification Report (held-out test set) ===")
    print(
        classification_report(
            y_test, y_pred, target_names=encoder.classes_, zero_division=0
        )
    )

    os.makedirs(os.path.dirname(model_out), exist_ok=True)
    joblib.dump({"model": clf, "encoder": encoder, "features": FEATURE_COLUMNS}, model_out)
    print(f"\nModel saved to: {model_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the music mood classifier.")
    parser.add_argument("--data", default="data/sample_tracks.csv", help="Path to training CSV")
    parser.add_argument("--out", default="models/mood_model.pkl", help="Where to save trained model")
    args = parser.parse_args()

    train(args.data, args.out)
