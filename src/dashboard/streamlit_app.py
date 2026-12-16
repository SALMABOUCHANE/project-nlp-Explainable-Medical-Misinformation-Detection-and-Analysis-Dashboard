"""Streamlit interface. Needs the FastAPI server to be running."""
import pandas as pd
import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(page_title="Medical Claim Analysis")
st.title("Medical Misinformation Detection")
st.caption("Enter a health claim in English.")

claim = st.text_area("Claim", placeholder="Vaccines cause autism")

if st.button("Analyze", type="primary"):
    try:
        response = requests.post(API_URL, json={"claim": claim}, timeout=10)
    except requests.RequestException:
        st.error("The API is not reachable. Start it with uvicorn first.")
        st.stop()

    if response.status_code == 400:
        st.warning(response.json()["detail"])
    elif not response.ok:
        st.error(f"API error {response.status_code}")
    else:
        result = response.json()
        st.subheader(f"Predicted class: {result['label']}")

        probabilities = pd.Series(result["probabilities"], name="Probability")
        st.bar_chart(probabilities)
        st.dataframe(probabilities.map("{:.2%}".format))

        if result["top_words"]:
            st.markdown("**Words that pushed the model towards this class**")
            st.dataframe(pd.DataFrame(result["top_words"]), hide_index=True)

        st.info(result["disclaimer"])