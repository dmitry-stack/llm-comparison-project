import pandas as pd
from pathlib import Path

# Import the evaluation function used to score model responses.
from src.evaluation.evaluator import evaluate_row


def evaluate_results(
    input_path: str = "data/results/raw_model_outputs.csv",
    output_path: str = "data/results/scored_model_outputs.csv"
):
    """
    Load raw model outputs from a CSV file,
    evaluate each response using the selected metrics,
    and save the scored results to a new CSV file.
    """

    # Read raw model outputs into a pandas dataframe.
    df = pd.read_csv(input_path)

    # Apply evaluation logic to each dataframe row and store it in a new "score" column.
    df["score"] = df.apply(
        lambda row: evaluate_row(row.to_dict()),
        axis=1
    )

    # Create output directory if it does not already exist.
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Save evaluated results to CSV file.
    df.to_csv(output_file, index=False)

    # Display confirmation message.
    print(f"Saved scored results to {output_file}")


# Execute only when the file is run directly.
if __name__ == "__main__":

    # Run the evaluation pipeline.
    evaluate_results()