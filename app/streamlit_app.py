from pathlib import Path

import streamlit as st

from inference import Predictor

st.set_page_config(page_title="Thermal foot inspection")
st.title("Thermal foot inspection")
st.warning("Research demo only. Not a medical device and not a diagnosis. Do not upload identifiable patient data.")


@st.cache_resource
def get_predictor():
    return Predictor()


samples = sorted((Path(__file__).parent / "samples").glob("*.png"))
upload = st.file_uploader("Upload a segmented plantar thermogram", type=["png", "jpg", "jpeg"])
choice = st.selectbox("Or pick a test-set sample", samples, format_func=lambda p: p.stem)
source = upload or choice

if source:
    try:
        score, label, img, heat = get_predictor()(source)
    except OSError:
        st.error("That file could not be read as an image.")
        st.stop()
    left, right = st.columns(2)
    left.image(img, caption="Input")
    right.image(heat, caption="Regions that raised the diabetic score")
    st.metric("Model score (not a calibrated probability)", f"{score:.2f}")
    st.write(f"Result: **{label}** (threshold {get_predictor().threshold:.2f})")

st.caption("Samples: Plantar Thermogram Database, Hernandez-Contreras et al., CC BY 4.0 (padded and resized).")
