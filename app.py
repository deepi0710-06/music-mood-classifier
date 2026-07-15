"""
app.py
------
Streamlit demo UI for the Music Mood Classifier & Playlist Generator.

Run with:
    streamlit run app.py

Two ways to get a mood prediction:
  1. Upload an audio file (.mp3/.wav) -> features are extracted with librosa.
  2. Manually enter Spotify-style audio features (e.g. copied from a
     dataset like Kaggle's "Spotify Tracks Dataset").

Either way, once a mood is predicted, a matching playlist is pulled
from data/sample_tracks.csv.
"""

import os
import sys
import tempfile

import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from mood_utils import mood_color  # noqa: E402
from playlist_generator import generate_playlist  # noqa: E402
from predict import predict_mood  # noqa: E402

MODEL_PATH = "models/mood_model.pkl"
LIBRARY_PATH = "data/sample_tracks.csv"

st.set_page_config(page_title="Music Mood Classifier", page_icon="🎧", layout="centered")

st.title("🎧 Music Mood Classifier & Playlist Generator")
st.write(
    "Detect a song's mood from its audio features (or an uploaded audio "
    "file) and get a matching playlist."
)

if not os.path.exists(MODEL_PATH):
    st.error(
        f"No trained model found at `{MODEL_PATH}`. "
        "Run `python src/train_model.py` first to train and save the model."
    )
    st.stop()

tab_upload, tab_manual = st.tabs(["🎵 Upload Audio", "🎚️ Enter Features Manually"])

features = None

with tab_upload:
    audio_file = st.file_uploader("Upload a song", type=["mp3", "wav", "m4a", "flac"])
    if audio_file is not None:
        with st.spinner("Analyzing audio..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(audio_file.name)[1]) as tmp:
                tmp.write(audio_file.read())
                tmp_path = tmp.name
            try:
                from audio_features import extract_features

                features = extract_features(tmp_path)
                st.success("Features extracted!")
                st.json(features)
            except Exception as e:
                st.error(f"Couldn't process this file: {e}")
            finally:
                os.remove(tmp_path)

with tab_manual:
    col1, col2, col3 = st.columns(3)
    with col1:
        danceability = st.slider("Danceability", 0.0, 1.0, 0.6)
        energy = st.slider("Energy", 0.0, 1.0, 0.6)
        valence = st.slider("Valence", 0.0, 1.0, 0.6)
    with col2:
        tempo = st.number_input("Tempo (BPM)", 40.0, 220.0, 120.0)
        acousticness = st.slider("Acousticness", 0.0, 1.0, 0.2)
        instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, 0.05)
    with col3:
        liveness = st.slider("Liveness", 0.0, 1.0, 0.15)
        speechiness = st.slider("Speechiness", 0.0, 1.0, 0.05)
        loudness = st.number_input("Loudness (dB)", -30.0, 0.0, -6.0)

    if st.button("Use these features"):
        features = {
            "danceability": danceability,
            "energy": energy,
            "valence": valence,
            "tempo": tempo,
            "acousticness": acousticness,
            "instrumentalness": instrumentalness,
            "liveness": liveness,
            "speechiness": speechiness,
            "loudness": loudness,
        }

if features:
    result = predict_mood(features, MODEL_PATH)
    mood = result["mood"]
    color = mood_color(mood)

    st.markdown(
        f"### Predicted mood: <span style='color:{color}'>**{mood}**</span> "
        f"({result['confidence']:.0%} confidence)",
        unsafe_allow_html=True,
    )

    st.subheader("Mood probability breakdown")
    st.bar_chart(result["probabilities"])

    st.subheader(f"🎶 Playlist for your {mood} mood")
    playlist = generate_playlist(LIBRARY_PATH, mood, size=10)
    st.dataframe(playlist, use_container_width=True)
