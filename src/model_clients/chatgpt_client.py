import os
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables from the .env file.
load_dotenv()

# Retrieve OpenAI API key from environment variables.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Stop execution if the API key is missing.
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY is missing.")

# Create OpenAI API client instance.
#
# The timeout parameter prevents requests
# from hanging indefinitely.
client = OpenAI(
    api_key=OPENAI_API_KEY,
    timeout=30.0,
)

# Identifier of the OpenAI model used in the project.
MODEL_IDENTIFIER = "gpt-4o-mini"


def generate(prompt: str) -> str:
    """
    Send a prompt to the OpenAI API
    and return the generated model response.
    """

    try:
        # Create a response using the selected OpenAI model.
        response = client.responses.create(

            # Model identifier used for generation.
            model=MODEL_IDENTIFIER,

            # Input prompt sent to the model.
            input=prompt,

            # Temperature controls response randomness.
            temperature=0.0,

            # Maximum number of generated output tokens.
            max_output_tokens=500,
        )

        # Return cleaned response text.
        return response.output_text.strip()

    except Exception as e:
        # Return formatted error message if the API request fails.
        return f"[OPENAI CHATGPT ERROR] {type(e).__name__}: {e}"