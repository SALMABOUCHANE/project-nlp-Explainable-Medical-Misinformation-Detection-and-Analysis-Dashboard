
from datasets import load_dataset

dataset = load_dataset(
    "ImperialCollegeLondon/health_fact",
    trust_remote_code=True
)

print(dataset)
print(dataset["train"][0])

dataset.save_to_disk("health_fact_data")


from datasets import load_from_disk
import pandas as pd

# Load the downloaded dataset
dataset = load_from_disk("health_fact_data")

# Display dataset information
print("\nDataset structure:")
print(dataset)

# Convert each split to DataFrame
train_df = dataset["train"].to_pandas()
valid_df = dataset["validation"].to_pandas()
test_df = dataset["test"].to_pandas()

print("\nNumber of samples:")
print("Train:", len(train_df))
print("Validation:", len(valid_df))
print("Test:", len(test_df))

# Display columns
print("\nColumns:")
print(train_df.columns.tolist())

# Display first sample
print("\nFirst sample:")
print(train_df.iloc[0].to_string())


# 1. Label distribution
print("\nLabel distribution:")
print(train_df["label"].value_counts(dropna=False))

# Official label mapping
label_mapping = {
    0: "False",
    1: "Mixture",
    2: "True",
    3: "Unproven",
    -1: "Missing"
}

print("\nLabels with names:")
print(
    train_df["label"]
    .map(label_mapping)
    .value_counts(dropna=False)
)

# 2. Missing values
print("\nMissing values:")
print(train_df.isnull().sum())

# 3. Check subjects
print("\nSome subjects:")
print(train_df["subjects"].head(15).to_string())

# 4. Check random claims
print("\nRandom claims:")
print(train_df[["claim", "label", "subjects"]]
      .sample(15, random_state=42)
      .to_string(index=False))

import re

# Health-related keywords
health_keywords = [
    "health", "medical", "medicine", "disease",
    "cancer", "virus", "covid", "coronavirus",
    "vaccine", "drug", "treatment", "doctor",
    "hospital", "patient", "symptom", "pregnancy",
    "diabetes", "heart", "brain", "infection",
    "nutrition", "mental health", "public health",
    "ebola", "lyme disease", "screening"
]

# Combine claim and subjects
text = (
    train_df["claim"].fillna("") + " " +
    train_df["subjects"].fillna("")
).str.lower()

pattern = r"\b(?:" + "|".join(
    re.escape(word) for word in health_keywords
) + r")\b"

health_mask = text.str.contains(pattern, regex=True)

print("\nHealth relevance:")
print("Potentially health-related:", health_mask.sum())
print("Potentially non-health:", (~health_mask).sum())
print("Health percentage:",
      round(health_mask.mean() * 100, 2), "%")

# Check empty strings
print("\nEmpty strings:")
for col in train_df.select_dtypes(include="object").columns:
    empty = train_df[col].fillna("").str.strip().eq("").sum()
    print(col, ":", empty)

# Inspect potentially non-health claims
print("\nPotentially non-health examples:")
print(
    train_df.loc[~health_mask, ["claim", "subjects"]]
    .head(20)
    .to_string(index=False)
)

# Manual inspection of 50 claims

sample = train_df[
    ["claim", "label", "subjects"]
].sample(50, random_state=21)

for i, row in sample.reset_index(drop=True).iterrows():
    print(f"\n--- Sample {i+1} ---")
    print("Claim:", row["claim"])
    print("Label:", row["label"])
    print("Subjects:", row["subjects"])

# Prepare the sample for manual annotation

review_sample = sample.reset_index(drop=True).copy()

review_sample["health_relevance"] = ""
review_sample["review_notes"] = ""

# Export to CSV
review_sample.to_csv(
    "health_relevance_review.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Manual review file created successfully!")
print("Number of samples:", len(review_sample))

annotations = [
    "health",       # 1
    "health",       # 2
    "health",       # 3
    "health",       # 4
    "health",       # 5
    "non_health",   # 6
    "non_health",   # 7
    "health",       # 8
    "non_health",   # 9
    "health",       # 10
    "health",       # 11
    "health",       # 12
    "health",       # 13
    "health",       # 14
    "health",       # 15
    "non_health",   # 16
    "non_health",   # 17
    "health",       # 18
    "non_health",   # 19
    "unclear",      # 20
    "health",       # 21
    "health",       # 22
    "health",       # 23
    "non_health",   # 24
    "non_health",   # 25
    "health",       # 26
    "non_health",   # 27
    "health",       # 28
    "health",       # 29
    "non_health",   # 30
    "non_health",   # 31
    "health",       # 32
    "health",       # 33
    "health",       # 34
    "health",       # 35
    "non_health",   # 36
    "health",       # 37
    "unclear",      # 38
    "non_health",   # 39
    "health",       # 40
    "health",       # 41
    "non_health",   # 42
    "health",       # 43
    "health",       # 44
    "health",       # 45
    "non_health",   # 46
    "health",       # 47
    "non_health",   # 48
    "health",       # 49
    "health"        # 50
]

assert len(review_sample) == len(annotations) == 50

review_sample["health_relevance"] = annotations

review_sample["review_notes"] = ""

review_sample.loc[
    review_sample.index.isin([19, 37]),
    "review_notes"
] = "Borderline case: requires scope decision"

review_sample.to_csv(
    "health_relevance_review.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Manual annotation completed!")
print(review_sample["health_relevance"].value_counts())

import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

# Align automated predictions with the same 50 samples
auto_predictions = pd.Series(
    health_mask,
    index=train_df.index
).loc[sample.index]

comparison = review_sample.copy()

comparison["auto_health"] = auto_predictions.values

comparison["auto_health"] = comparison["auto_health"].map({
    True: "health",
    False: "non_health"
})

# Exclude unclear samples from evaluation
evaluation = comparison[
    comparison["health_relevance"] != "unclear"
].copy()

y_true = evaluation["health_relevance"]
y_pred = evaluation["auto_health"]

print("Accuracy:", accuracy_score(y_true, y_pred))

print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    labels=["health", "non_health"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_true,
    y_pred,
    labels=["health", "non_health"]
))

# Display disagreements
print("\nDisagreements:")
print(
    comparison[
        (comparison["health_relevance"] != "unclear") &
        (comparison["health_relevance"] != comparison["auto_health"])
    ][["claim", "health_relevance", "auto_health"]].to_string(index=False)
)
# 1. Accuracy
print("Accuracy:", accuracy_score(y_true, y_pred))

# 2. Classification Report
print("\nClassification Report:")
print(classification_report(
    y_true,
    y_pred,
    labels=["health", "non_health"],
    zero_division=0
))

# 3. Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(
    y_true,
    y_pred,
    labels=["health", "non_health"]
))

# 4. Disagreements
print("\nDisagreements:")
print(
    comparison[
        (comparison["health_relevance"] != "unclear") &
        (comparison["health_relevance"] != comparison["auto_health"])
    ][["claim", "health_relevance", "auto_health"]]
    .to_string(index=False)
)
for name, df in [
    ("Train", train_df),
    ("Validation", valid_df),
    ("Test", test_df)
]:
    print(f"\n{name}")
    print(df["label"].value_counts().sort_index())