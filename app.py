import json
from pathlib import Path

import joblib
import streamlit as st

from topic_model import predict

ROOT = Path(__file__).parent
st.set_page_config(page_title="Game review", layout="centered")


@st.cache_resource
def load():
    model = joblib.load(ROOT / "models.joblib")["LSA"]
    labels = json.loads((ROOT / "topic_labels.json").read_text(encoding="utf-8"))
    return model, labels["LSA"]


st.title("Game Review Topic Explorer")
review = st.text_area("Your review", height=160)
if st.button("Find topic", type="primary"):
    if not review.strip():
        st.write("Enter a review first.")
    else:
        try:
            model, labels = load()
            result = predict(review, model, "LSA")
            topic = labels.get(str(result[0])) if result is not None else None
            st.write(topic or "Try adding a little more detail to your review.")
        except FileNotFoundError:
            st.write("The topic finder is unavailable right now.")
