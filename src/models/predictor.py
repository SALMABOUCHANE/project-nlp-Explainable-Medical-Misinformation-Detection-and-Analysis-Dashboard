
"""Load the saved model once and predict the veracity class of a claim."""

import json
import re
from pathlib import Path

import joblib

from ..preprocessing.text_cleaning import preprocess


# ==================================================
# 1. Paths and configuration
# ==================================================

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"

MAX_CHARS = 5000


# ==================================================
# 2. Medical keyword validation
# ==================================================

MEDICAL_KEYWORDS = {
    "health", "medical", "medicine", "disease", "illness",
    "symptom", "treatment", "therapy", "drug", "medication",
    "vaccine", "vaccination", "virus", "viral", "infection",
    "bacteria", "antibiotic", "cancer", "tumor", "tumour",
    "heart", "lung", "blood", "brain", "immune", "immunity",
    "diabetes", "obesity", "smoking", "pregnancy", "pregnant",
    "nutrition", "vitamin", "protein", "cholesterol",
    "blood pressure", "covid", "coronavirus", "flu",
    "exercise", "antidepressant", "alzheimer", "stroke"
}


def is_health_related(text: str) -> bool:
    """Check whether the text contains at least one medical keyword."""

    text = text.lower()

    for keyword in MEDICAL_KEYWORDS:
        pattern = r"\b" + re.escape(keyword) + r"\b"

        if re.search(pattern, text):
            return True

    return False


# ==================================================
# 3. Load saved model components once
# ==================================================

vectorizer = joblib.load(
    MODELS_DIR / "tfidf_vectorizer.pkl"
)

model = joblib.load(
    MODELS_DIR / "best_logistic_regression.pkl"
)

labels = json.loads(
    (MODELS_DIR / "label_mapping.json").read_text(
        encoding="utf-8"
    )
)


# ==================================================
# 4. Prediction function
# ==================================================

def predict(claim: str, top_n: int = 5) -> dict:
    """
    Predict the veracity class of a medical claim.

    Returns:
        - Predicted label
        - Class probabilities
        - Top words contributing to the predicted class
    """

    # 1. Input validation

    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("The claim is empty or invalid.")

    if len(claim) > MAX_CHARS:
        raise ValueError(
            f"The claim is longer than {MAX_CHARS} characters."
        )

    # 2. Medical relevance validation

    if not is_health_related(claim):
        raise ValueError(
            "This text does not appear to be a medical "
            "or health-related claim. "
            "Please enter a health-related claim."
        )

    # 3. Text preprocessing

    cleaned_text = preprocess(claim)

    if not cleaned_text or not cleaned_text.strip():
        raise ValueError(
            "No valid text remains after preprocessing."
        )

    # 4. TF-IDF transformation

    features = vectorizer.transform([cleaned_text])

    if features.nnz == 0:
        raise ValueError(
            "No known words. Please enter an English claim."
        )

    # 5. Prediction

    probabilities = model.predict_proba(features)[0]

    best = probabilities.argmax()

    predicted_class = model.classes_[best]

    # 6. Class probabilities

    class_probabilities = {
        labels[str(class_id)]: round(float(probability), 4)
        for class_id, probability in zip(
            model.classes_, probabilities
        )
    }

    # 7. Explainability: word contributions

    words = vectorizer.get_feature_names_out()

    class_coef = model.coef_[best]

    contributions = []

    for index, value in zip(
        features.indices,
        features.data
    ):

        contribution = float(
            value * class_coef[index]
        )

        contributions.append({
            "word": str(words[index]),
            "contribution": contribution
        })

    # Sort by contribution

    contributions.sort(
        key=lambda item: item["contribution"],
        reverse=True
    )

    # Keep only positive contributions

    top_words = [
        {
            "word": item["word"],
            "contribution": round(
                item["contribution"], 4
            )
        }
        for item in contributions
        if item["contribution"] > 0
    ][:top_n]

    # 8. Return results

    return {
        "label": labels[str(predicted_class)],
        "probabilities": class_probabilities,
        "top_words": top_words
    }
