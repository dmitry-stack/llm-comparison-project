import sys
import os

# Add the project root directory to the Python path
# so that imports from the src package work correctly.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

import streamlit as st
import pandas as pd
import requests

# Configure Streamlit page settings
st.set_page_config(page_title="Evaluate LLMs", layout="wide")

# Base URL of the FastAPI backend
API_BASE_URL = "http://127.0.0.1:8000"


# Sends a prompt to the selected model endpoint
# and returns the generated response.
def call_model_api(prompt_text: str, endpoint: str) -> str:
    res = requests.get(
        f"{API_BASE_URL}/{endpoint}",
        params={"prompt": prompt_text},
        timeout=120,
    )
    res.raise_for_status()
    return res.json()["response"]


# Sends evaluation payload to the backend
# and retrieves evaluation metric scores.
def call_evaluation_api(payload: dict) -> dict:
    res = requests.post(
        f"{API_BASE_URL}/evaluate_row",
        json=payload,
        timeout=60,
    )
    res.raise_for_status()
    return res.json()


# Saves evaluation results into the database.
def save_evaluation_results(results: list[dict]) -> dict:
    res = requests.post(
        f"{API_BASE_URL}/save_results",
        json=results,
        timeout=60,
    )
    res.raise_for_status()
    return res.json()


# Main page responsible for dataset upload,
# model selection, evaluation, and displaying results.
def evaluate_page():

    # Button allowing the user to return to the home page.
    if st.button("Home Page"):
        st.switch_page("app.py")

    # Page title and description.
    st.title("LLM Evaluation Dashboard")
    st.write(
        "Upload your prompts dataset, select a model, and start the evaluation process."
    )

    # Mapping between UI model names and backend endpoints.
    model_endpoints = {
        "ChatGPT (GPT-4o)": "chatgpt",
        "Gemini (1.5 Pro)": "gemini",
        "PLLuM": "pllum",
    }

    # File uploader for datasets.
    uploaded_file = st.file_uploader("Upload Dataset (CSV file)", type=["csv", "txt"])

    # Dropdown menu for model selection.
    model_choice = st.selectbox(
        "Select model to evaluate:",
        ["ChatGPT (GPT-4o)", "Gemini (1.5 Pro)", "PLLuM"],
    )

    # Continue only if a dataset was uploaded.
    if uploaded_file is not None:

        try:
            # Attempt to load the dataset using tab-separated format.
            df = pd.read_csv(uploaded_file, sep="\t")

            # If only one column is detected,
            # try reading the file as comma-separated CSV.
            if len(df.columns) == 1:
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, sep=",")

            # Remove unnecessary whitespace from column names.
            df.columns = df.columns.str.strip()

            # Replace missing values with empty strings.
            df = df.fillna("")

        except Exception as e:
            st.error(f"Error reading file: {e}")
            return

        # Display uploaded dataset preview.
        st.write("### Dataset Preview:")
        st.dataframe(df.head(), use_container_width=True)

        st.write("---")

        # Start evaluation when the user clicks the button.
        if st.button(f"Run Evaluation with {model_choice}", type="primary"):

            # Verify required dataset columns.
            required_columns = ["prompt", "reference_answer", "evaluation_type"]

            missing_cols = [col for col in required_columns if col not in df.columns]

            if missing_cols:
                st.error(
                    f"Error: The uploaded dataset is missing required columns: {', '.join(missing_cols)}"
                )

                st.info(f"Columns found in your file: {', '.join(df.columns)}")

                st.stop()

            # Progress bar displayed during evaluation.
            progress_bar = st.progress(
                0,
                text="Generating responses and evaluating...",
            )

            # Lists storing generated responses and scores.
            model_responses = []
            evaluation_scores = []

            total_rows = len(df)

            # Backend endpoint corresponding to selected model.
            selected_endpoint = model_endpoints[model_choice]

            # Iterate through all prompts in the dataset.
            for i, (_, row) in enumerate(df.iterrows(), start=1):

                # Extract evaluation fields from dataset row.
                prompt_text = str(row["prompt"])
                reference = str(row["reference_answer"])
                eval_type = str(row["evaluation_type"])
                req_keywords = str(row.get("required_keywords", ""))
                opt_keywords = str(row.get("optional_keywords", ""))

                # Generate model response.
                try:
                    actual_response = call_model_api(prompt_text, selected_endpoint)

                except Exception as e:
                    actual_response = f"API Error: {e}"

                model_responses.append(actual_response)

                # Evaluate generated response.
                try:

                    eval_payload = {
                        "response": actual_response,
                        "reference_answer": reference,
                        "required_keywords": req_keywords,
                        "optional_keywords": opt_keywords,
                        "evaluation_type": eval_type,
                    }

                    # Request evaluation metrics from backend.
                    eval_result = call_evaluation_api(eval_payload)

                    # Prepare payload for database storage.
                    save_payload = [
                        {
                            "model": selected_endpoint,
                            "prompt": prompt_text,
                            "response": actual_response,
                            "reference_answer": reference,
                            "evaluation_type": eval_type,
                            "metric": metric,
                            "score": float(score),
                        }
                        for metric, score in eval_result.items()
                    ]

                    # Save evaluation results.
                    save_evaluation_results(save_payload)

                    # Format evaluation scores for display.
                    formatted_score = " | ".join(
                        [f"{k}: {v}" for k, v in eval_result.items()]
                    )

                except Exception as e:
                    formatted_score = f"Eval Error: {e}"

                evaluation_scores.append(formatted_score)

                # Update progress bar.
                progress = i / total_rows

                progress_bar.progress(
                    progress,
                    text=f"Processed {i} of {total_rows} prompts...",
                )

            # Remove progress bar after evaluation is complete.
            progress_bar.empty()

            st.success("Evaluation completed successfully!")

            # Add generated responses and scores to the dataframe.
            df["model_response"] = model_responses
            df["score"] = evaluation_scores

            st.write("### Evaluation Results:")

            # Columns displayed in the results table.
            display_columns = [
                "task_id",
                "category",
                "prompt",
                "reference_answer",
                "model_response",
                "score",
            ]

            # Keep only columns that exist in the dataset.
            available_columns = [col for col in display_columns if col in df.columns]

            # Display evaluation results table.
            st.dataframe(df[available_columns], use_container_width=True)

            st.write("---")
            st.write("### Download Results")

            # Convert dataframe to downloadable CSV format.
            csv_data = df.to_csv(index=False, sep="\t", encoding="utf-8-sig").encode(
                "utf-8-sig"
            )

            # Download button for final results.
            st.download_button(
                label="Download Final CSV",
                data=csv_data,
                file_name=f"results_{model_choice.split()[0].lower()}.csv",
                mime="text/csv",
            )


# Run the evaluation page if the file is executed directly.
if __name__ == "__main__":
    evaluate_page()