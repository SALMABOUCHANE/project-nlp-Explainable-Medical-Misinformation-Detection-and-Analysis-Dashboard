
"""Load the saved model once and predict the veracity class of a claim."""

import json
from pathlib import Path

import joblib

from ..preprocessing.text_cleaning import preprocess


# Paths and configuration
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
MAX_CHARS = 5000

# Load saved components once
vectorizer = joblib.load(MODELS_DIR / "tfidf_vectorizer.pkl")
model = joblib.load(MODELS_DIR / "best_logistic_regression.pkl")

labels = json.loads(
    (MODELS_DIR / "label_mapping.json").read_text(encoding="utf-8")
)


def predict(claim: str, top_n: int = 5) -> dict:
    """
    Predict the veracity class of a medical claim.

    Returns:
        - Predicted label
        - Class probabilities
        - Top words contributing to the prediction
    """

    # 1. Input validation
    if not claim or not claim.strip():
        raise ValueError("The claim is empty.")

    if len(claim) > MAX_CHARS:
        raise ValueError(
            f"The claim is longer than {MAX_CHARS} characters."
        )

    # 2. Text preprocessing
    cleaned_text = preprocess(claim)

    if not cleaned_text or not cleaned_text.strip():
        raise ValueError("No valid text remains after preprocessing.")

    # 3. TF-IDF transformation
    features = vectorizer.transform([cleaned_text])

    if features.nnz == 0:
        raise ValueError(
            "No known words. Please enter an English claim."
        )

    # 4. Prediction
    probabilities = model.predict_proba(features)[0]

    best = probabilities.argmax()
    predicted_class = model.classes_[best]

    # 5. Class probabilities
    class_probabilities = {
        labels[str(class_id)]: round(float(probability), 4)
        for class_id, probability in zip(
            model.classes_, probabilities
        )
    }

    # 6. Explainability: word contributions
    words = vectorizer.get_feature_names_out()
    class_coef = model.coef_[best]

    contributions = []

    for index, value in zip(features.indices, features.data):

        contribution = float(value * class_coef[index])

        contributions.append({
            "word": str(words[index]),
            "contribution": contribution
        })

    # Sort by contribution (highest first)
    contributions.sort(
        key=lambda item: item["contribution"],
        reverse=True
    )

    # Keep only positive contributions
    top_words = [
        {
            "word": item["word"],
            "contribution": round(item["contribution"], 4)
        }
        for item in contributions
        if item["contribution"] > 0
    ][:top_n]

    # 7. Return results
    return {
        "label": labels[str(predicted_class)],

        "probabilities": class_probabilities,

        "top_words": top_words
    }
