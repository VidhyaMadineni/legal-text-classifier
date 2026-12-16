"""Streamlit demo: paste a passage from a judgment, see how it treats the case it cites.

Local:  pip install -r demo/requirements.txt && streamlit run demo/streamlit_app.py
(MODEL_SOURCE may point to a local folder with the same files as the Hugging Face repo.)
"""

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from predictor import REPO, Predictor, fetch  # noqa: E402

st.set_page_config(page_title="Legal Citation Classifier", layout="centered")

EXAMPLE_TITLE = "House v The King [1936] HCA 40 ; (1936) 55 CLR 499"
EXAMPLE_TEXT = (
    "The principles governing appellate review of a discretionary judgment are well settled. It must appear that some "
    "error has been made in exercising the discretion, for example by acting upon a wrong principle or by mistaking "
    "the facts. We apply those principles here."
)


@st.cache_resource(show_spinner="Loading the models (first visit only, about a minute)...")
def load() -> Predictor:
    return Predictor(fetch(os.environ.get("MODEL_SOURCE", REPO)))


st.title("Legal Citation Classifier")
st.write(
    "When an Australian court judgment cites an earlier case, it treats it in a particular way: it may **cite** it, "
    "**apply** it, **follow** it, **distinguish** it, and so on. Paste the passage around a citation to see which."
)

if st.button("Fill in an example"):
    st.session_state["title"], st.session_state["text"] = EXAMPLE_TITLE, EXAMPLE_TEXT
title = st.text_input("Cited case (optional)", key="title")
text = st.text_area("Passage from the judgment around the citation", height=200, key="text")

if st.button("Classify", type="primary") and text.strip():
    with st.spinner("Reading the passage..."):
        out = load().predict(title, text)
    avg = pd.Series(out["average"]).sort_values(ascending=False)
    st.subheader(f"Most likely: {avg.index[0]} ({avg.iloc[0]:.0%})")
    top = (avg.head(5) * 100).rename_axis("treatment").reset_index(name="probability")
    st.dataframe(top, hide_index=True, use_container_width=True, column_config={
        "probability": st.column_config.ProgressColumn("probability", format="%.0f%%", min_value=0, max_value=100)})
    with st.expander("Each model on its own"):
        st.dataframe(pd.DataFrame(out).sort_values("average", ascending=False).style.format("{:.1%}"))
elif not text.strip():
    st.caption("Paste a passage, or fill in the example.")

st.divider()
st.caption(
    "Average of a fine-tuned ModernBERT (30%) and a TF-IDF logistic regression (70%). Test macro-F1 0.395 over 10 "
    "classes: about half of the passages are classified correctly, and the model is often over-confident. A learning "
    "project, not legal advice. Code and evaluation: "
    "[github.com/VidhyaMadineni/legal-text-classifier](https://github.com/VidhyaMadineni/legal-text-classifier) · "
    "Model: [huggingface.co/Vidhyamadineni/legal-citation-classifier]"
    "(https://huggingface.co/Vidhyamadineni/legal-citation-classifier)"
)
