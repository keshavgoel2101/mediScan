"""mediScan UI.  streamlit run app/streamlit_app.py"""

import pandas as pd
import streamlit as st

from mediscan.constants import DISCLAIMER
from mediscan.predict import Predictor

st.set_page_config(page_title="mediScan", page_icon="🩺")


@st.cache_resource
def load() -> Predictor:
    return Predictor.load()


pred = load()
pretty = lambda s: s.replace("_", " ")

st.title("mediScan")
st.warning(DISCLAIMER)

if "picked" not in st.session_state:
    st.session_state.picked = []

mode = st.radio("Input", ["Pick symptoms", "Describe in words"], horizontal=True)
unmatched: list[str] = []
text = ""
if mode == "Pick symptoms":
    st.multiselect(
        "Symptoms", pred.symptoms, key="picked", format_func=pretty,
    )  # fmt: skip
    symptoms = list(st.session_state.picked)
else:
    text = st.text_area("Describe your symptoms", placeholder="headache, tummy ache and a cough")
    symptoms = []
    if text.strip():
        r = pred.predict_topk(text, k=1)
        symptoms = r.matched_symptoms
        unmatched = r.unmatched_inputs
        if symptoms:
            st.write("Understood as: " + " ".join(f"`{pretty(s)}`" for s in symptoms))
        if unmatched:
            st.caption("Not recognised: " + ", ".join(unmatched))

k = st.slider("Conditions to show", 3, 5, 5)
if mode == "Describe in words" and text.strip():
    query = text  # keep the raw text so emergency wording is checked even without a match
else:
    query = symptoms
if query:
    res = pred.predict_topk(query, k=k)
    if res.urgency:
        what = "; ".join(pretty(f) for f in res.red_flags)
        if res.urgency == "emergency":
            st.error(f"Possible emergency ({what}). Call emergency services now.")
        else:
            st.warning(f"Needs prompt attention ({what}). See a doctor today.")
    if res.predictions:
        st.subheader("Conditions consistent with your symptoms")
        st.caption(
            "A relative score within this dataset, not a real-world likelihood. Only 41 "
            "conditions are covered; anything else is mapped to the closest of them. "
            f"Confidence: **{res.confidence}**"
        )
        df = pd.DataFrame(res.predictions).set_index("disease")
        df.columns = ["relative score"]
        st.bar_chart(df)
        st.dataframe(df.style.format({"relative score": "{:.1%}"}))
        if res.followups:
            st.subheader("Would any of these also apply?")
            for f in res.followups:
                if mode == "Pick symptoms":
                    st.button(
                        f["question"],
                        key=f"f_{f['symptom']}",
                        on_click=lambda s=f["symptom"]: st.session_state.picked.append(s),
                    )
                else:
                    st.write("• " + f["question"])
    else:
        st.info(res.message)
else:
    st.info("Choose or describe at least one symptom.")
