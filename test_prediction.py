
from src.models.predictor import predict

claim = "Vaccines train the immune system to recognize specific pathogens."

result = predict(claim)

print("\nPredicted class:", result["label"])

print("\nClass probabilities:")

for label, probability in result["probabilities"].items():
    print(f"{label}: {probability * 100:.2f}%")

print("\nTop contributing words:")

for item in result["top_words"]:
    print(item["word"], item["contribution"])
