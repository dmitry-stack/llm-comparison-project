import time
from pathlib import Path
import pandas as pd

# Import dataset loading and prompt construction utilities.
from src.dataset_loader import load_tasks
from src.prompt_builder import build_prompt

# Import model clients used for benchmark evaluation.
from src.model_clients import (
    chatgpt_client,
    gemini_client,
    pllum_client,
)


# Dictionary mapping model names to their generation functions.
# Each function accepts a prompt and returns a generated response.
MODEL_CLIENTS = {
    "chatgpt": chatgpt_client.generate,
    "gemini": gemini_client.generate,
    "pllum": pllum_client.generate,
}


def run_benchmark(
    output_path: str = "data/results/raw_model_outputs.csv"
) -> pd.DataFrame:
    """
    Run benchmark evaluation on all configured models.

    The function:
    - loads evaluation tasks,
    - builds prompts,
    - sends prompts to each model,
    - measures response latency,
    - collects generated responses,
    - and stores the results in a CSV file.
    """

    # Load evaluation tasks from dataset.
    tasks = load_tasks()

    # Limit the number of tasks for testing/debugging purposes.
    tasks = tasks[:1]

    # List used to store benchmark results.
    results = []

    # Iterate through all evaluation tasks.
    for task in tasks:

        # Build the final prompt sent to the model.
        prompt = build_prompt(task)

        # Run the same prompt through each configured model.
        for model_name, generate_fn in MODEL_CLIENTS.items():

            # Start timer before model request.
            start = time.perf_counter()

            # Generate model response.
            response = generate_fn(prompt)

            # Stop timer after receiving response.
            end = time.perf_counter()

            # Store benchmark result information.
            results.append({
                "task_id": task["task_id"],
                "category": task["category"],
                "language": task["language"],
                "evaluation_type": task["evaluation_type"],
                "model": model_name,
                "prompt": prompt,
                "response": response,

                # Measured response latency in seconds.
                "response_time_sec": round(end - start, 4),

                # Length of generated response.
                "response_length": len(response),

                # Reference evaluation data.
                "reference_answer": task["reference_answer"],
                "required_keywords": ";".join(task["required_keywords"]),
                "optional_keywords": ";".join(task["optional_keywords"]),
                "source": task["source"],
            })

        # Delay between benchmark iterations
        # to avoid API rate limits.
        time.sleep(15)

    # Convert results list into pandas dataframe.
    df = pd.DataFrame(results)

    # Create output directory if it does not exist.
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Save raw benchmark results to CSV.
    df.to_csv(output_file, index=False)

    return df


# Execute benchmark only when the file is run directly.
if __name__ == "__main__":

    # Run benchmark pipeline.
    df = run_benchmark()

    # Display preview of benchmark results.
    print(df.head())

    # Display number of saved benchmark rows.
    print(f"Saved {len(df)} rows.")