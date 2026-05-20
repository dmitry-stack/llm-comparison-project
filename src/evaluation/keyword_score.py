def keyword_score(response: str, required_keywords: list[str], optional_keywords: list[str]) -> float:
    # Normalize response text for case-insensitive keyword matching.
    response_lower = response.lower()

    # Count how many required and optional keywords appear in the response.
    required_hits = sum(1 for kw in required_keywords if kw.lower() in response_lower)
    optional_hits = sum(1 for kw in optional_keywords if kw.lower() in response_lower)

    required_score = required_hits / len(required_keywords) if required_keywords else 1.0
    optional_score = optional_hits / len(optional_keywords) if optional_keywords else 0.0

    if optional_keywords:
        return round(0.8 * required_score + 0.2 * optional_score, 4)
    return round(required_score, 4)