"""
predict.py
----------
Loads the trained model and predicts the mood of a song given its
audio features (either passed directly as a dict, or looked up from a
row in a features CSV).

Usage (CLI demo):
    python src/predict.py --model models/mood_model.pkl \
        --danceability 0.8 --energy 0.85 --valence 0.9 --tempo 128 \
        --acousticness 0.1 --instrumentalness 0.02 --liveness 0.2 \
        --speechiness 0.05 --loudness -5.0
"""

import argparse

import joblib
import pandas as pd


def load_model(model_path: str):
    bundle = joblib.load(model_path)
    return bundle["model"], bundle["encoder"], bundle["features"]


def predict_mood(features: dict, model_path: str = "models/mood_model.pkl") -> dict:
    """
    Predict mood for a single song.

    Args:
        features: dict with keys matching the training feature columns
                  (danceability, energy, valence, tempo, acousticness,
                   instrumentalness, liveness, speechiness, loudness).
        model_path: path to the saved model bundle.

    Returns:
        dict with 'mood' (str) and 'confidence' (float, 0-1) and
        'probabilities' (dict of mood -> probability).
    """
    model, encoder, feature_cols = load_model(model_path)

    row = pd.DataFrame([{col: features[col] for col in feature_cols}])
    pred_idx = model.predict(row)[0]
    probs = model.predict_proba(row)[0]

    mood = encoder.inverse_transform([pred_idx])[0]
    prob_map = {label: float(p) for label, p in zip(encoder.classes_, probs)}

    return {
        "mood": mood,
        "confidence": float(max(probs)),
        "probabilities": prob_map,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict the mood of a song from its audio features.")
    parser.add_argument("--model", default="models/mood_model.pkl")
    parser.add_argument("--danceability", type=float, required=True)
    parser.add_argument("--energy", type=float, required=True)
    parser.add_argument("--valence", type=float, required=True)
    parser.add_argument("--tempo", type=float, required=True)
    parser.add_argument("--acousticness", type=float, required=True)
    parser.add_argument("--instrumentalness", type=float, required=True)
    parser.add_argument("--liveness", type=float, required=True)
    parser.add_argument("--speechiness", type=float, required=True)
    parser.add_argument("--loudness", type=float, required=True)
    args = parser.parse_args()

    feats = {
        "danceability": args.danceability,
        "energy": args.energy,
        "valence": args.valence,
        "tempo": args.tempo,
        "acousticness": args.acousticness,
        "instrumentalness": args.instrumentalness,
        "liveness": args.liveness,
        "speechiness": args.speechiness,
        "loudness": args.loudness,
    }

    result = predict_mood(feats, args.model)
    print(f"Predicted mood: {result['mood']}  (confidence: {result['confidence']:.2%})")
    print("Full probability breakdown:")
    for mood, p in sorted(result["probabilities"].items(), key=lambda x: -x[1]):
        print(f"  {mood:<10} {p:.2%}")
