
"""Load the saved BERT model once and predict the veracity class of a claim."""

import json
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.models.medical_relevance import check_medical_relevance


# ==================================================
# 1. Paths and configuration
# ==================================================

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"

MODEL_DIR = MODELS_DIR / "bert_weighted_model"

MAX_CHARS = 5000
MAX_LENGTH = 128

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==================================================
# 2. Load BERT components once
# ==================================================

tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))

model = AutoModelForSequenceClassification.from_pretrained(
    str(MODEL_DIR)
)

model.to(DEVICE)
model.eval()

labels = json.loads(
    (MODELS_DIR / "label_mapping.json").read_text(
        encoding="utf-8"
    )
)


# ==================================================
# 3. Prediction function
# ==================================================

def predict(claim: str, top_n: int = 5) -> dict:
    """
    Predict the veracity class of a medical or health claim.

    Returns:
        - Predicted label
        - Class probabilities
        - Empty top_words list (not available with this model)
    """

    # 1. Input validation

    if not isinstance(claim, str) or not claim.strip():
        raise ValueError("The claim is empty or invalid.")

    if len(claim) > MAX_CHARS:
        raise ValueError(
            f"The claim is longer than {MAX_CHARS} characters."
        )

    # 2. Medical relevance validation

    relevance = check_medical_relevance(claim)

    if not relevance["is_health_related"]:
        raise ValueError(relevance["message"])

    # 3. Tokenization

    inputs = tokenizer(
        claim,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    # 4. Prediction

    with torch.no_grad():
        outputs = model(**inputs)

        probabilities = torch.softmax(
            outputs.logits,
            dim=-1
        )[0]

    predicted_class = int(
        torch.argmax(probabilities).item()
    )

    # 5. Class probabilities

    class_probabilities = {
        labels[str(class_id)]: round(
            float(probabilities[class_id].item()), 4
        )
        for class_id in range(len(probabilities))
    }

    # 6. Return results

    return {
        "label": labels[str(predicted_class)],
        "probabilities": class_probabilities,
        "top_words": []
    }
