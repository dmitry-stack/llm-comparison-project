import os
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

# Load environment variables from the .env file.
load_dotenv()

# Retrieve HuggingFace API token from environment variables.
HF_TOKEN = os.getenv("HF_API_KEY")

# Stop execution if the API token is missing.
if not HF_TOKEN:
    raise ValueError("HF_TOKEN is missing.")

# Create HuggingFace inference client instance.
client = InferenceClient(api_key=HF_TOKEN)

# Identifier of the PLLuM model used in the project.
MODEL_NAME = "CYFRAGOVPL/PLLuM-12B-chat:featherless-ai"


def generate(prompt: str) -> str:
    """
    Send a prompt to the PLLuM model
    hosted through HuggingFace Inference API
    and return the generated response.
    """

    try:
        # Create chat completion request.
        completion = client.chat.completions.create(

            # Selected PLLuM model identifier.
            model=MODEL_NAME,

            # Conversation messages sent to the model.
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],

            # Maximum number of generated tokens.
            max_tokens=500,

            # Temperature controls randomness of generation.
            temperature=0.0,
        )

        # Return cleaned generated response text.
        return completion.choices[0].message.content.strip()

    except Exception as e:
        # Return formatted error message if the request fails.
        return f"[PLLuM ERROR] {type(e).__name__}: {e}"