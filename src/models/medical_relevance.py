
from src.data_understanding.medical_relevance import is_health_related


def check_medical_relevance(claim):
    """
    Check whether a claim is related to health or medicine.
    """

    if not is_health_related(claim):
        return {
            "is_health_related": False,
            "message": "This claim is outside the medical and health domain."
        }

    return {
        "is_health_related": True,
        "message": "This claim is related to health or medicine."
    }


if __name__ == "__main__":

    test_claims = [
        "Vaccines help protect people from infectious diseases.",
        "The government announced a new economic policy."
    ]

    for claim in test_claims:
        result = check_medical_relevance(claim)

        print("\nClaim:", claim)
        print("Result:", result)
