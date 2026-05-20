from fastapi import FastAPI

# Import model-specific generation functions.
# Each function sends a prompt to a particular LLM provider
# and returns the generated response.
from src.model_clients.chatgpt_client import generate as chatgpt_generate
from src.model_clients.gemini_client import generate as gemini_generate
from src.model_clients.pllum_client import generate as pllum_generate

# Import dataset loading, evaluation, and database utilities.
from src.dataset_loader import load_tasks
from src.evaluation.evaluator import evaluate_row
from src.storage.database import fetch_evaluation_results, save_evaluation_result
from src.storage.database import init_db

from pydantic import BaseModel
import time

# Import model identifiers used for connection verification.
from src.model_clients.chatgpt_client import MODEL_IDENTIFIER as CHATGPT_MODEL
from src.model_clients.gemini_client import MODEL_IDENTIFIER as GEMINI_MODEL
from src.model_clients.pllum_client import MODEL_NAME as PLLUM_MODEL


# Defines the expected structure of evaluation results
# received by the /save_results endpoint.
class EvaluationResult(BaseModel):
    model: str
    prompt: str
    response: str
    reference_answer: str | None = None
    evaluation_type: str
    metric: str
    score: float


# Initialize the SQLite database when the API starts.
init_db()

# Create the FastAPI application instance.
app = FastAPI()


@app.get("/")
def read_root():
    # Health check endpoint used to confirm that the backend is running.
    return {"message": "LLM Comparison API is running!"}


@app.get("/chatgpt")
def read_chatgpt_response(prompt: str):
    # Sends the prompt to the ChatGPT/OpenAI client.
    return {"response": chatgpt_generate(prompt)}


@app.get("/gemini")
def read_gemini_response(prompt: str):
    # Sends the prompt to the Gemini client.
    return {"response": gemini_generate(prompt)}


@app.get("/pllum")
def read_pllum_response(prompt: str):
    # Sends the prompt to the PLLuM client.
    return {"response": pllum_generate(prompt)}


@app.get("/datasets")
def read_datasets():
    # Loads available evaluation tasks from the dataset loader.
    tasks = load_tasks()
    return {"tasks": tasks}


@app.post("/evaluate_row")
def evaluate_single(row: dict):
    # Evaluates a single model response using selected metrics.
    return evaluate_row(row)


@app.post("/save_results")
def save_evaluation_results(results: list[EvaluationResult]):
    # Saves multiple evaluation results into the database.
    for result in results:
        save_evaluation_result(**result.dict())

    return {"message": "Evaluation results saved successfully!"}


@app.get("/retrieve_results")
def retrieve_evaluation_results(model: str = None):
    # Retrieves stored evaluation results.
    # If a model name is provided, only results for that model are returned.
    results = fetch_evaluation_results(model=model)
    return {"results": results}


@app.get("/verify_model/{model_alias}")
def verify_model(model_alias: str):
    # Maps short model aliases used by the frontend
    # to the actual provider, model identifier, and generator function.
    model_configs = {
        "chatgpt": {
            "provider": "OpenAI API",
            "configured_model": CHATGPT_MODEL,
            "generator": chatgpt_generate,
        },
        "gemini": {
            "provider": "Google Gemini API",
            "configured_model": GEMINI_MODEL,
            "generator": gemini_generate,
        },
        "pllum": {
            "provider": "HuggingFace",
            "configured_model": PLLUM_MODEL,
            "generator": pllum_generate,
        },
    }

    # Return an error if the requested model alias is unknown.
    if model_alias not in model_configs:
        return {
            "status": "failed",
            "error": f"Unknown model alias: {model_alias}",
        }

    model = model_configs[model_alias]

    # Start timer to measure response latency.
    start_time = time.time()

    try:
        # Send a small test prompt to verify that the selected model responds.
        response = model["generator"](
            "Reply only with: connection successful"
        )

        # Calculate request latency in milliseconds.
        latency_ms = round((time.time() - start_time) * 1000, 2)

        # Return verification result for frontend display.
        return {
            "status": "connected",
            "alias": model_alias,
            "provider": model["provider"],
            "configured_model": model["configured_model"],
            "latency_ms": latency_ms,
            "response_preview": response[:100],
        }

    except Exception as e:
        # Return failure details if the model request fails.
        return {
            "status": "failed",
            "alias": model_alias,
            "provider": model["provider"],
            "configured_model": model["configured_model"],
            "error": str(e),
        }
