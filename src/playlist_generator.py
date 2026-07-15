"""
playlist_generator.py
----------------------
Generates a playlist of tracks matching a target mood, drawn from a
song library (CSV with the same feature columns as the training data).

Usage:
    python src/playlist_generator.py --mood Happy --size 10
"""

import argparse

import pandas as pd

from mood_utils import label_dataframe


def generate_playlist(
    library_path: str,
    target_mood: str,
    size: int = 10,
    sort_by: str = "popularity",
) -> pd.DataFrame:
    """
    Build a playlist of songs matching the target mood.

    Args:
        library_path: path to CSV containing the song library
                       (must include valence, energy, and metadata columns).
        target_mood: one of "Happy", "Sad", "Energetic", "Calm".
        size: number of tracks to include.
        sort_by: column to rank candidates by before truncating to `size`
                 (defaults to popularity, highest first).

    Returns:
        DataFrame of the selected playlist tracks.
    """
    df = pd.read_csv(library_path)
    df = label_dataframe(df)  # adds a 'mood' column via valence/energy quadrant

    matches = df[df["mood"] == target_mood]

    if matches.empty:
        raise ValueError(f"No tracks found for mood '{target_mood}' in library.")

    if sort_by in matches.columns:
        matches = matches.sort_values(sort_by, ascending=False)

    playlist = matches.head(size).reset_index(drop=True)
    display_cols = [c for c in ["track_name", "artist", "mood", "popularity"] if c in playlist.columns]
    return playlist[display_cols]


def generate_from_seed_song(
    library_path: str,
    seed_features: dict,
    size: int = 10,
) -> pd.DataFrame:
    """
    Convenience wrapper: given a seed song's own features (e.g. from
    predict.py or audio_features.py), infer its mood and build a
    matching playlist.
    """
    from mood_utils import label_mood

    mood = label_mood(seed_features["valence"], seed_features["energy"])
    return generate_playlist(library_path, mood, size=size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a mood-based playlist.")
    parser.add_argument("--library", default="data/sample_tracks.csv")
    parser.add_argument("--mood", required=True, choices=["Happy", "Sad", "Energetic", "Calm"])
    parser.add_argument("--size", type=int, default=10)
    args = parser.parse_args()

    playlist = generate_playlist(args.library, args.mood, size=args.size)
    print(f"\n🎵 Playlist for mood: {args.mood}\n" + "-" * 40)
    print(playlist.to_string(index=False))
