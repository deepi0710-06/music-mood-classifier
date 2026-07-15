"""
audio_features.py
------------------
Extracts approximate Spotify-style audio features directly from a raw
audio file (.mp3 / .wav) using librosa, so the classifier can be used
on real, unlabeled audio -- not just a features spreadsheet.

These are *proxy* estimates (Spotify's own valence/danceability models
are proprietary and trained on huge labeled datasets), but they are
directional and good enough for a portfolio-grade mood classifier.

Requires: librosa, numpy
    pip install librosa numpy

Usage:
    python src/audio_features.py --file path/to/song.mp3
"""

import argparse

import librosa
import numpy as np


def extract_features(file_path: str, duration: int = 60) -> dict:
    """
    Load an audio file and estimate the 9 features used by the model.

    Args:
        file_path: path to an audio file (mp3, wav, etc.)
        duration: seconds of audio to analyze (default: first 60s).

    Returns:
        dict of estimated features matching FEATURE_COLUMNS in train_model.py
    """
    y, sr = librosa.load(file_path, duration=duration)

    # Tempo (BPM)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    tempo = float(np.atleast_1d(tempo)[0])

    # Energy proxy: RMS (root-mean-square) loudness, normalized to 0-1
    rms = librosa.feature.rms(y=y)[0]
    energy = float(np.clip(np.mean(rms) * 8, 0, 1))  # scaled heuristically

    # Loudness in dB (mean, not normalized -- matches Spotify's raw dB scale)
    loudness = float(librosa.amplitude_to_db(rms, ref=np.max).mean())

    # Danceability proxy: beat strength / rhythm regularity via onset autocorrelation
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    if onset_env.size > 0 and onset_env.std() > 0:
        pulse = librosa.beat.plp(onset_envelope=onset_env, sr=sr)
        danceability = float(np.clip(np.mean(pulse) * 3, 0, 1))
    else:
        danceability = 0.5

    # Valence proxy: major/minor-ish brightness via spectral centroid + chroma balance
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    centroid_norm = float(np.clip(np.mean(centroid) / (sr / 4), 0, 1))
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    chroma_var = float(np.clip(1 - np.std(np.mean(chroma, axis=1)), 0, 1))
    valence = float(np.clip((centroid_norm * 0.6 + chroma_var * 0.4), 0, 1))

    # Acousticness proxy: inverse of spectral flatness (noisiness)
    flatness = librosa.feature.spectral_flatness(y=y)[0]
    acousticness = float(np.clip(1 - np.mean(flatness) * 20, 0, 1))

    # Instrumentalness proxy: inverse of zero-crossing rate (speech tends to be higher ZCR)
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    instrumentalness = float(np.clip(1 - np.mean(zcr) * 5, 0, 1))

    # Liveness proxy: variance of RMS envelope (studio tracks tend to be more uniform)
    liveness = float(np.clip(np.std(rms) * 10, 0, 1))

    # Speechiness proxy: mean zero-crossing rate directly
    speechiness = float(np.clip(np.mean(zcr) * 3, 0, 1))

    return {
        "danceability": round(danceability, 3),
        "energy": round(energy, 3),
        "valence": round(valence, 3),
        "tempo": round(tempo, 1),
        "acousticness": round(acousticness, 3),
        "instrumentalness": round(instrumentalness, 3),
        "liveness": round(liveness, 3),
        "speechiness": round(speechiness, 3),
        "loudness": round(loudness, 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract audio features from a song file.")
    parser.add_argument("--file", required=True, help="Path to an audio file (mp3/wav)")
    parser.add_argument("--duration", type=int, default=60, help="Seconds of audio to analyze")
    args = parser.parse_args()

    features = extract_features(args.file, duration=args.duration)
    print("Extracted features:")
    for k, v in features.items():
        print(f"  {k:<18} {v}")
