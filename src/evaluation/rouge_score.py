from rouge_score import rouge_scorer

# Calculates ROUGE-L similarity score between
# the generated response and the reference answer.
#
# ROUGE-L is based on the longest common subsequence (LCS)
# between two texts and measures similarity in structure
# and wording.
#
# The stemming option allows words with similar roots
# to be matched more effectively.
#
# Returns:
# - F1-score rounded to 4 decimal places
def rouge_l_score(response: str, reference: str) -> float:

    # Initialize ROUGE scorer with ROUGE-L metric.
    scorer = rouge_scorer.RougeScorer(
        ["rougeL"],
        use_stemmer=True
    )

    # Compute similarity scores.
    scores = scorer.score(reference, response)

    # Return ROUGE-L F1 measure.
    return round(scores["rougeL"].fmeasure, 4)