from pathlib import Path
import pandas as pd


# Required columns that must exist in the dataset file.
# These columns define the structure expected by the evaluation pipeline.
REQUIRED_COLUMNS = {
    "task_id",
    "category",
    "language",
    "prompt",
    "reference_answer",
    "required_keywords",
    "optional_keywords",
    "evaluation_type",
    "source",
}


def parse_keywords(value: str) -> list[str]:
    """
    Convert a semicolon-separated keyword string
    into a cleaned Python list.

    Example:
        "python; ai; llm"
        ->
        ["python", "ai", "llm"]

    Empty or missing values return an empty list.
    """

    # Handle missing or empty values.
    if pd.isna(value) or not str(value).strip():
        return []

    # Split keywords by semicolon and remove extra whitespace.
    return [item.strip() for item in str(value).split(";") if item.strip()]


def load_tasks(csv_path: str = "data/processed/first_phase_tasks.csv") -> list[dict]:
    """
    Load evaluation tasks from a CSV file.

    The function:
    - validates dataset structure,
    - preprocesses keyword fields,
    - fills missing values,
    - and converts the dataframe into a list of dictionaries.
    """

    # Create a Path object for the dataset file.
    path = Path(csv_path)

    # Verify that the dataset file exists.
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    # Load CSV file into a pandas dataframe.
    df = pd.read_csv(path)

    # Check whether all required columns exist.
    missing = REQUIRED_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # Convert keyword strings into Python lists.
    df["required_keywords"] = df["required_keywords"].apply(parse_keywords)
    df["optional_keywords"] = df["optional_keywords"].apply(parse_keywords)

    # Replace missing values with empty strings
    # and ensure consistent string formatting.
    df["reference_answer"] = df["reference_answer"].fillna("").astype(str)
    df["prompt"] = df["prompt"].fillna("").astype(str)
    df["category"] = df["category"].fillna("").astype(str)
    df["language"] = df["language"].fillna("").astype(str)
    df["evaluation_type"] = df["evaluation_type"].fillna("").astype(str)
    df["source"] = df["source"].fillna("").astype(str)

    # Convert dataframe rows into a list of dictionaries.
    return df.to_dict(orient="records")


# Execute only when the file is run directly.
if __name__ == "__main__":

    # Load evaluation tasks from the dataset.
    tasks = load_tasks()

    # Display basic dataset information for debugging/testing.
    print(f"Loaded {len(tasks)} tasks.")
    print(tasks[0])