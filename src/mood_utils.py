"""
mood_utils.py
--------------
Defines how raw audio features (valence, energy, etc.) get mapped to a
human-readable mood label, based on Russell's Circumplex Model of Affect.

Circumplex model places emotion on two axes:
    - Valence: how positive/pleasant (low -> negative, high -> positive)
    - Energy (Arousal): how intense/active (low -> calm, high -> energetic)

Quadrants:
    High Valence + High Energy -> Happy / Excited
    High Valence + Low  Energy -> Calm / Relaxed
    Low  Valence + High Energy -> Angry / Tense
    Low  Valence + Low  Energy -> Sad / Depressed
"""

MOOD_LABELS = ["Happy", "Sad", "Energetic", "Calm"]

VALENCE_THRESHOLD = 0.5
ENERGY_THRESHOLD = 0.5


def label_mood(valence: float, energy: float) -> str:
    """
    Map a (valence, energy) pair to one of four mood classes.

    Args:
        valence: float in [0, 1], musical positiveness.
        energy: float in [0, 1], intensity/activity.

    Returns:
        One of "Happy", "Sad", "Energetic", "Calm".
    """
    if valence >= VALENCE_THRESHOLD and energy >= ENERGY_THRESHOLD:
        return "Happy"
    elif valence >= VALENCE_THRESHOLD and energy < ENERGY_THRESHOLD:
        return "Calm"
    elif valence < VALENCE_THRESHOLD and energy >= ENERGY_THRESHOLD:
        return "Energetic"  # tense/angry-leaning, grouped as high-intensity
    else:
        return "Sad"


def label_dataframe(df, valence_col: str = "valence", energy_col: str = "energy"):
    """
    Apply label_mood() row-wise to a pandas DataFrame and return a new
    DataFrame with an added 'mood' column.
    """
    df = df.copy()
    df["mood"] = df.apply(
        lambda row: label_mood(row[valence_col], row[energy_col]), axis=1
    )
    return df


def mood_color(mood: str) -> str:
    """Optional helper: hex color per mood, handy for UI badges/charts."""
    palette = {
        "Happy": "#FFD93D",
        "Sad": "#4D6A92",
        "Energetic": "#E4572E",
        "Calm": "#6BCB77",
    }
    return palette.get(mood, "#999999")
