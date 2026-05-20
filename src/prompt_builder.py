def build_prompt(task: dict) -> str:
    # Extract task metadata and build a structured prompt for the model.
    category = task["category"]
    language = task["language"]
    prompt = task["prompt"]

    return f"""
        Task category: {category}
        Language: {language}

        Task:
        {prompt}
    """.strip()