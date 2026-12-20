from src.models.predictor import predict

test_claims = [
    "Drinking bleach can cure COVID-19.",
    "Vaccines train the immune system to recognize specific pathogens.",
    "TEST FAKE TEST",
    "The weather is beautiful today."
]

for claim in test_claims:
    print("\nClaim:", claim)

    try:
        result = predict(claim)
        print("Prediction:", result["label"])
        print("Probabilities:", result["probabilities"])

    except ValueError as error:
        print("Rejected:", error)

test_claims = [
    "Drinking bleach can cure COVID-19.",
    "Smoking increases the risk of lung cancer.",
    "Vaccines train the immune system to recognize specific pathogens.",
    "Vitamin C prevents all infections."
]

for claim in test_claims:
    print("\nClaim:", claim)

    try:
        result = predict(claim)
        print("Prediction:", result["label"])
        print("Probabilities:", result["probabilities"])

    except ValueError as error:
        print("Rejected:", error)