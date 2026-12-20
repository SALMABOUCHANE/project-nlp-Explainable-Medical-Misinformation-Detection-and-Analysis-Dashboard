
import re


HEALTH_KEYWORDS = [
    
    "health", "medical", "medicine", "medicines",
    "disease", "diseases", "cancer", "virus", "viruses",
    "covid", "coronavirus", "vaccine", "vaccines",
    "drug", "drugs", "treatment", "treatments",
    "doctor", "doctors", "hospital", "hospitals",
    "patient", "patients", "symptom", "symptoms",
    "pregnancy", "diabetes", "heart", "brain",
    "infection", "infections", "nutrition",
    "mental health", "public health", "ebola",
    "lyme disease", "screening", "surgery",
    "therapy", "medication", "medications",
    "diagnosis", "blood pressure", "obesity",
    "allergy", "allergies", "seizure", "seizures",
    "infectious", "clinical", "doctor", "clinical trial"
]
HEALTH_KEYWORDS.extend([
    "cancers",
    "vitamin", "vitamins",
    "deficiency", "deficiencies",
    "scurvy",
    "blood type", "blood types",
    "blood group", "blood groups",
    "flu", "fever", "asthma",
    "stroke", "hypertension",
    "immune system", "immunity",
    "side effects",
    "cholesterol", "blood sugar",
    "body temperature", "dehydration",
    "tooth decay", "cavities", "dental",
    "human aging", "human ageing",
    "anti-aging", "anti-ageing",
    "herbal remedy", "herbal treatment"
])


def is_health_related(text):
    if not isinstance(text, str) or not text.strip():
        return False

    text = text.lower()

    for keyword in HEALTH_KEYWORDS:
        pattern = r"\b" + re.escape(keyword) + r"\b"

        if re.search(pattern, text):
            return True
        

    return False

if __name__ == "__main__":

    test_claims = [
        "Vaccines help protect people from infectious diseases.",
        "Drinking bleach can cure COVID-19.",
        "The government announced a new economic policy.",
        "Regular exercise improves heart health.",
        "A new movie will be released next week."
    ]

    for claim in test_claims:
        result = is_health_related(claim)

        print("\nClaim:", claim)
        print("Health-related:", result)
