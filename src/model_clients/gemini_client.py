import os
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables from the .env file.
load_dotenv()

# Retrieve Gemini API key from environment variables.
api_key = os.getenv("GEMINI_API_KEY")

# Stop execution if the API key is missing.
if not api_key:
    raise ValueError("GEMINI_API_KEY is missing.")

# Configure the Gemini API client using the provided API key.
genai.configure(api_key=api_key)

# Identifier of the Gemini model used in the project.
MODEL_IDENTIFIER = "models/gemini-2.5-flash"


def generate(prompt: str) -> str:
    """
    Send a prompt to the Gemini API
    and return the generated model response.
    """

    try:
        # Create Gemini model instance.
        model = genai.GenerativeModel(MODEL_IDENTIFIER)

        # Generate content using the provided prompt.
        response = model.generate_content(prompt)

        # Return cleaned response text.
        return response.text.strip()

    except Exception as e:
        # Return formatted error message if the API request fails.
        return f"[GEMINI ERROR] {type(e).__name__}: {e}"