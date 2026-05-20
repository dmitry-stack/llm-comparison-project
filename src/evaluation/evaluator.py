from src.evaluation.exact_match import exact_match_score
from src.evaluation.keyword_score import keyword_score
from src.evaluation.rouge_score import rouge_l_score


def evaluate_row(row: dict) -> dict:
    # Determine which evaluation metrics should be applied for this task.
    evaluation_type = row["evaluation_type"]
    evaluation_results = {}

    # Multiple evaluation types can be combined by separating them with semicolons.
    for type in evaluation_type.split(";"):

        # Exact match returns 1.0 when the normalized response exactly equals the reference.
        if type == "exact":
            evaluation_results["exact"] = exact_match_score(row["response"], row["reference_answer"])

        # Keyword scoring measures required and optional keyword coverage in the response.
        if type == "keywords":
            required = row["required_keywords"].split(";") if row["required_keywords"] else []
            optional = row["optional_keywords"].split(";") if row["optional_keywords"] else []
            evaluation_results["keywords"] = keyword_score(row["response"], required, optional)

        # Rouge+keywords blends semantic similarity with keyword coverage.
        if type == "rouge_keywords":
            rouge = rouge_l_score(row["response"], row["reference_answer"])

            required = row["required_keywords"].split(";") if row["required_keywords"] else []
            optional = row["optional_keywords"].split(";") if row["optional_keywords"] else []
            kw = keyword_score(row["response"], required, optional)

            evaluation_results["rouge_keywords"] = round(0.7 * rouge + 0.3 * kw, 4)

    return evaluation_results