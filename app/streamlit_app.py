"""Streamlit demo: upload a bird recording, get the predicted species.

uv run streamlit run app/streamlit_app.py
MODEL_PATH=path/to/best.pt uv run streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from birdclf.audio import log_mel
from birdclf.predict import BirdClassifier

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "runs/hrnet/best.pt"))

st.set_page_config(page_title="Bird Audio Classifier", page_icon="🐦", layout="centered")


@st.cache_resource
def get_classifier() -> BirdClassifier:
    return BirdClassifier(MODEL_PATH)


def pretty(name: str) -> str:
    return name.replace("_", " ")


st.title("🐦 Bird species from sound")
st.caption(
    "HRNet trained on log-mel spectrograms of 62 bird species found in Nepal and South Asia. "
    "Upload a recording; long recordings are scanned in overlapping 5-second windows."
)

if not MODEL_PATH.exists():
    st.error(
        f"No trained model at `{MODEL_PATH}`. Train one with `uv run birdclf-train`, "
        "or set the MODEL_PATH environment variable."
    )
    st.stop()

clf = get_classifier()
with st.sidebar:
    st.subheader("Model")
    st.write(f"{len(clf.classes)} species · device: `{clf.device}`")
    with st.expander("Species list"):
        st.write("\n".join(f"- {pretty(c)}" for c in clf.classes))

uploaded = st.file_uploader("Audio file", type=["wav", "mp3", "flac", "ogg", "m4a"])
if uploaded is None:
    st.info("Upload a recording to start.")
    st.stop()

st.audio(uploaded)
with st.spinner("Computing spectrogram and running the model..."):
    audio, _ = librosa.load(io.BytesIO(uploaded.getvalue()), sr=clf.audio_cfg.sample_rate)
    if len(audio) < clf.audio_cfg.sample_rate // 2:
        st.error("The recording is shorter than half a second.")
        st.stop()
    max_len = int(clf.audio_cfg.max_seconds * clf.audio_cfg.sample_rate)
    if len(audio) > max_len:
        st.warning(f"Only the first {clf.audio_cfg.max_seconds:.0f} seconds are analysed.")
        audio = audio[:max_len]
    pred = clf.predict_audio(audio)

top = pred.top(5)
best_name, best_p = top[0]
st.success(f"**{pretty(best_name)}** — {best_p:.0%} confidence")
if best_p < 0.4:
    st.caption(
        "Low confidence: the recording may be noisy, very short, or a species not in the list."
    )

fig, ax = plt.subplots(figsize=(7, 2.6))
names = [pretty(n) for n, _ in top][::-1]
probs = [p * 100 for _, p in top][::-1]
ax.barh(names, probs, color=["#9bb8d3"] * 4 + ["#2e6da4"])
ax.set_xlim(0, 100)
ax.set_xlabel("probability (%)")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
st.pyplot(fig)

spec = log_mel(audio, clf.audio_cfg)
fig, ax = plt.subplots(figsize=(8, 2.8))
seconds = len(audio) / clf.audio_cfg.sample_rate
ax.imshow(spec, origin="lower", aspect="auto", cmap="magma", extent=[0, seconds, 0, spec.shape[0]])
ax.set_xlabel("time (s)")
ax.set_ylabel("mel bin")
ax.set_title("Log-mel spectrogram (model input)")
fig.tight_layout()
st.pyplot(fig)

if len(pred.window_probs) > 1:
    st.subheader("Per-window predictions")
    idx = np.argsort(-pred.probs)[:3]
    hop = clf.audio_cfg.segment_frames // 2 * clf.audio_cfg.hop_length / clf.audio_cfg.sample_rate
    t = np.arange(len(pred.window_probs)) * hop
    st.line_chart(
        {pretty(clf.classes[i]): pred.window_probs[:, i] for i in idx} | {"time": t}, x="time"
    )
