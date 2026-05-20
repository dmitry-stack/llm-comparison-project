# Calculates exact match score between model response
# and reference answer.
#
# The comparison is case-insensitive and ignores
# leading/trailing whitespace.
#
# Returns:
# - 1.0 if responses are identical
# - 0.0 otherwise
def exact_match_score(response: str, reference: str) -> float:

    # Normalize both texts before comparison.
    response = response.strip().lower()
    reference = reference.strip().lower()

    # Return binary exact match score.
    return 1.0 if reference == response else 0.0