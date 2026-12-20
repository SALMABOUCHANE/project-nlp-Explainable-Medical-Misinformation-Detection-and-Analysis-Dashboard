from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

MODEL_PATH = "models/bert_weighted_model"

loaded_tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

loaded_model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

loaded_model.eval()
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report
)
import pandas as pd
import torch

test_path = "data/processed/test.csv"
test_df = pd.read_csv(test_path)

predictions = []

for claim in test_df["claim"]:
    inputs = loaded_tokenizer(
        str(claim),
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = loaded_model(**inputs)

    prediction = outputs.logits.argmax(dim=-1).item()
    predictions.append(prediction)

y_true = test_df["label"].values
y_pred = predictions

print("Accuracy:", accuracy_score(y_true, y_pred))

print(classification_report(
    y_true,
    y_pred,
    labels=[0, 1, 2, 3],
    target_names=["False", "Mixture", "True", "Unproven"],
    zero_division=0
))