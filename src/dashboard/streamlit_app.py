
"""Streamlit interface for Medical Misinformation Detection.

Run API:
    uvicorn api.main:app --reload --port 8000

Run dashboard:
    streamlit run src/dashboard/streamlit_app.py
"""

import pandas as pd
import requests
import streamlit as st


# ============================================================
# Configuration
# ============================================================

API_URL = "http://127.0.0.1:8000/predict"
TIMEOUT = 10


# ============================================================
# Page configuration
# ============================================================

st.set_page_config(
    page_title="Medical Claim Analysis",
    page_icon="🩺",
    layout="centered",
)


# ============================================================
# Custom styling
# ============================================================

st.markdown(
    """
    <style>
      .block-container {
          padding-top: 2.2rem;
          max-width: 780px;
      }

      .hero {
          background: linear-gradient(
              135deg, #0f766e 0%, #115e59 55%, #134e4a 100%
          );
          border-radius: 16px;
          padding: 1.6rem 1.8rem;
          margin-bottom: 1.4rem;
          color: #f0fdfa;
      }

      .hero h1 {
          margin: 0 0 .35rem 0;
          font-size: 1.85rem;
          color: #ffffff;
      }

      .hero p {
          margin: 0;
          color: #ccfbf1;
          font-size: .95rem;
      }

      .result-card {
          border: 1px solid rgba(128, 128, 128, .28);
          border-left: 5px solid #0f766e;
          border-radius: 12px;
          padding: 1rem 1.2rem;
          margin-bottom: 1.1rem;
      }

      .result-card .label {
          font-size: .72rem;
          letter-spacing: .12em;
          text-transform: uppercase;
          opacity: .65;
          margin-bottom: .25rem;
      }

      .result-card .value {
          font-size: 1.5rem;
          font-weight: 650;
      }

      .disclaimer {
          border-radius: 10px;
          padding: .8rem 1rem;
          font-size: .88rem;
          background: rgba(15, 118, 110, .10);
          border: 1px solid rgba(15, 118, 110, .35);
      }

      div[data-testid="stButton"] > button,
      div[data-testid="stFormSubmitButton"] > button {
          width: 100%;
          border-radius: 10px;
          padding: .55rem 1rem;
          font-weight: 600;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# Header
# ============================================================

st.markdown(
    """
    <div class="hero">
      <h1>Medical Misinformation Detection</h1>
      <p>
        Enter a health claim in English and see how the model
        classifies it.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# Claim input
# ============================================================

with st.form("claim_form"):

    claim = st.text_area(
        "Claim",
        height=110,
        placeholder="e.g. Vaccines cause autism",
        help="One claim per analysis. English only.",
        max_chars=5000,
    )

    submitted = st.form_submit_button(
        "Analyze",
        type="primary",
    )


# ============================================================
# Prediction request
# ============================================================

if submitted:

    # Clear previous prediction before a new request
    st.session_state.pop("prediction_result", None)
    st.session_state.pop("prediction_error", None)

    if not claim.strip():

        st.warning("Please enter a claim before analyzing.")

    else:

        try:

            with st.spinner("Analyzing your claim..."):

                response = requests.post(
                    API_URL,
                    json={"claim": claim.strip()},
                    timeout=TIMEOUT,
                )

            if response.status_code == 400:

                st.session_state["prediction_error"] = (
                    response.json().get(
                        "detail",
                        "Invalid input.",
                    )
                )

            elif not response.ok:

                st.session_state["prediction_error"] = (
                    f"API error {response.status_code}"
                )

            else:

                st.session_state["prediction_result"] = (
                    response.json()
                )

        except requests.RequestException:

            st.session_state["prediction_error"] = (
                "The API is not reachable. "
                "Please start the FastAPI server first."
            )


# ============================================================
# Display validation errors
# ============================================================

error = st.session_state.get("prediction_error")

if error:
    st.warning(f"⚠️ {error}")


# ============================================================
# Display successful prediction only
# ============================================================

result = st.session_state.get("prediction_result")

if result:

    st.divider()

    probabilities = pd.Series(
        result["probabilities"],
        name="Probability",
    )

    # --------------------------------------------------------
    # Predicted class
    # --------------------------------------------------------

    st.markdown(
        f"""
        <div class="result-card">
          <div class="label">Predicted class</div>
          <div class="value">{result['label']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------------
    # Highest class probability
    # --------------------------------------------------------

    top_class = probabilities.idxmax()
    highest_probability = probabilities.max()

    left, right = st.columns(2)

    left.metric(
        "Most likely class",
        top_class,
    )

    right.metric(
        "Highest class probability",
        f"{highest_probability:.1%}",
    )

    # --------------------------------------------------------
    # Class probabilities
    # --------------------------------------------------------

    st.markdown("#### Class probabilities")

    st.bar_chart(probabilities)

    with st.expander(
        "Probability breakdown",
        expanded=False,
    ):

        table = probabilities.map(
            "{:.2%}".format
        ).rename("Probability")

        st.dataframe(
            table,
            use_container_width=True,
        )

    # --------------------------------------------------------
    # Explainability
    # --------------------------------------------------------

    st.markdown("#### Explainability")

    st.caption(
        "Words with positive contributions to the predicted "
        "class score according to the Logistic Regression model."
    )

    top_words = result.get("top_words") or []

    if top_words:

        words_df = pd.DataFrame(top_words)

        # API returns "contribution", not "weight"
        if "contribution" in words_df.columns:

            words_df["contribution"] = pd.to_numeric(
                words_df["contribution"],
                errors="coerce",
            )

            words_df = words_df.sort_values(
                "contribution",
                ascending=False,
            )

        st.dataframe(
            words_df,
            hide_index=True,
            use_container_width=True,
        )

    else:

        st.caption(
            "No positive word contributions were returned."
        )

    # --------------------------------------------------------
    # Disclaimer
    # --------------------------------------------------------

    st.markdown(
        f"""
        <div class="disclaimer">
            ℹ️ {result['disclaimer']}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# Footer
# ============================================================

st.markdown(
    """
    <div style="
        text-align:center;
        color:#87939f;
        font-size:0.82rem;
        margin-top:2.5rem;
    ">
        Medical Misinformation Detection | NLP Project
    </div>
    """,
    unsafe_allow_html=True,
)
