"""mediScan UI.  streamlit run app/streamlit_app.py"""

import streamlit as st
from theme import css, hero_html, section

from mediscan.constants import DISCLAIMER
from mediscan.predict import Predictor, label_for

st.set_page_config(page_title="mediScan", page_icon="🩺", layout="wide")

st.markdown(css(), unsafe_allow_html=True)

EXAMPLES = {
    "Skin rash": ["itching", "skin_rash", "nodal_skin_eruptions"],
    "Flu-like": ["high_fever", "cough", "headache", "fatigue"],
    "Stomach": ["stomach_pain", "vomiting", "nausea", "diarrhoea"],
    "Chest (red flag)": ["chest_pain", "breathlessness"],
}
CONF_BADGE = {"high": "green", "medium": "orange", "low": "red"}


@st.cache_resource
def load() -> Predictor:
    return Predictor.load()


def set_picked(symptoms: list[str]):
    st.session_state.picked = [s for s in symptoms if s in pred.symptoms]


def add_picked(symptom: str):
    if symptom not in st.session_state.picked:
        st.session_state.picked = [*st.session_state.picked, symptom]


def clear_all():
    st.session_state.picked = []
    st.session_state.text = ""


pred = load()
st.session_state.setdefault("picked", [])
st.session_state.setdefault("text", "")

# ---------- sidebar ----------
with st.sidebar:
    st.header("Settings")
    k = st.slider("Conditions to show", 3, 5, 5)
    st.button("Clear everything", on_click=clear_all, use_container_width=True)
    st.divider()
    st.subheader("About")
    st.caption(
        "Ranks 41 conditions from a public, synthetic dataset by how well they fit the symptoms "
        "you give. Scores are relative within that dataset, not real-world likelihoods. "
        "With only 1-2 symptoms the ranking is unreliable. Nothing you enter is stored."
    )

# ---------- header ----------
st.markdown(hero_html(), unsafe_allow_html=True)
st.markdown(f'<div class="disclaimer"><b>Important.</b> {DISCLAIMER}</div>', unsafe_allow_html=True)

left, right = st.columns([5, 6], gap="large")

# ---------- input ----------
with left, st.container(border=True):
    st.markdown(section(1, "Your symptoms"), unsafe_allow_html=True)
    tab_pick, tab_text = st.tabs(["Pick from list", "Describe in words"])
    with tab_pick:
        st.multiselect(
            "Symptoms",
            pred.symptoms,
            key="picked",
            format_func=label_for,
            placeholder="Search and select symptoms",
        )
        st.caption("Quick examples")
        cols = st.columns(len(EXAMPLES))
        for col, (name, syms) in zip(cols, EXAMPLES.items()):
            col.button(
                name, key=f"ex_{name}", on_click=set_picked, args=(syms,), use_container_width=True
            )
    with tab_text:
        st.text_area(
            "Describe how you feel",
            key="text",
            height=130,
            placeholder="e.g. bad headache, tummy ache and a dry cough since yesterday",
        )

    text = st.session_state.text.strip()
    matched, unmatched = [], []
    if text:
        m = pred.matcher.match(text)
        matched, unmatched = m.matched, list(m.unmatched)
    symptoms = list(dict.fromkeys([*st.session_state.picked, *matched]))

    if symptoms:
        st.markdown("**Using these symptoms**")
        st.pills("Using", [label_for(s) for s in symptoms], selection_mode="multi",
                 default=[label_for(s) for s in symptoms], disabled=True,
                 label_visibility="collapsed")  # fmt: skip
    if unmatched:
        st.caption("Not recognised, so ignored: " + ", ".join(f"“{u}”" for u in unmatched))

# ---------- results ----------
with right, st.container(border=True):
    st.markdown(section(2, "Conditions that fit"), unsafe_allow_html=True)
    if not symptoms and not text:
        st.info("Pick or describe at least one symptom to see results.")
    else:
        res = pred.predict_topk(symptoms, k=k, extra_text=text or None) if symptoms else None
        if res is None:
            res = pred.predict_topk(text, k=k)  # nothing matched: still scans for emergency wording

        if res.urgency:
            what = "; ".join(label_for(f) for f in res.red_flags)
            if res.urgency == "emergency":
                st.error(
                    f"**Possible emergency** ({what}). Call emergency services now.", icon="🚨"
                )
            else:
                st.warning(f"**Needs prompt attention** ({what}). See a doctor today.", icon="⚠️")

        if not res.predictions:
            st.info(res.message or "No known symptoms were recognised.")
        else:
            top, rest = res.predictions[0], res.predictions[1:]
            st.markdown(
                f'<div class="top-card"><div class="label">Best match</div><div class="name">{top["disease"]}</div>'
                f'<div class="score">{top["probability"]:.0%}</div></div>',
                unsafe_allow_html=True,
            )
            st.badge(f"Confidence: {res.confidence}", color=CONF_BADGE[res.confidence])
            if res.confidence == "low":
                st.caption("Too little to go on: add more symptoms for a more useful ranking.")
            for p in rest:
                st.markdown(f'<div class="row-name">{p["disease"]} · {p["probability"]:.0%}</div>',
                            unsafe_allow_html=True)  # fmt: skip
                st.progress(min(max(p["probability"], 0.0), 1.0))
            st.caption(
                "Relative scores within this dataset, not real-world likelihoods. Only 41 "
                "conditions are covered; anything else is mapped to the closest one."
            )

            if res.followups:
                st.markdown(section(3, "Does any of this also apply?"), unsafe_allow_html=True)
                for f in res.followups:
                    st.button(
                        f"＋ {f['question']}",
                        key=f"f_{f['symptom']}",
                        on_click=add_picked,
                        args=(f["symptom"],),
                        use_container_width=True,
                    )

st.markdown(
    '<div class="footer">mediScan is an educational project, not a medical device. '
    "Built on a public synthetic dataset; artwork is original and drawn in code.</div>",
    unsafe_allow_html=True,
)
