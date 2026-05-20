import requests
import streamlit as st
from streamlit_card import card

# Configure the main Streamlit page.
st.set_page_config(
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Shared styling used by all navigation cards
# on the home page.
CARD_STYLE = {
    "card": {
        "width": "100%",
        "height": "260px",
        "min-width": "200px",
        "border-radius": "20px",
        "box-shadow": "0 10px 30px rgba(0,0,0,0.5)",
        "padding": "20px",
        "background": "linear-gradient(135deg, #182447, #1e293b)",
        "color": "white",
        "display": "flex",
        "flex-direction": "column",
        "justify-content": "center",
        "align-items": "center",
        "text-align": "center",
    },
    "title": {
        "font-size": "30px",
        "font-weight": "700",
    },
    "text": {
        "font-size": "15px",
        "max-width": "80%",
        "color": "#cbd5f5",
    },
}


def model_card(title, text, key, page):
    # Render a clickable model card.

    if card(title=title, text=text, key=key, styles=CARD_STYLE):
        st.switch_page(page)


def retrieve_evaluation_results(model: str = None):
    # Retrieve saved evaluation results from the backend.

    res = requests.get(
        "http://127.0.0.1:8000/retrieve_results",
        params={"model": model} if model else None,
        timeout=60,
    )

    # Raise an exception if the backend request failed.
    res.raise_for_status()

    return res.json()


def intro():
    """
    Render the application introduction section
    and model navigation cards.
    """

    st.title("LLM Comparison Project")
    st.caption(
        "Authors: Anastasiia Artemova, Maksym Suprun, Pramika Singh Jha, Dmitry Hais"
    )

    st.write("""
    Welcome to the LLM Comparison Project!
    This system evaluates multiple LLMs such as ChatGPT, Gemini, and PLLuM.
    """)

    st.write("## Choose a model to evaluate:")

    # Create four columns for model/evaluation cards.
    col1, col2, col3, col4 = st.columns([1.2, 1.2, 1.2, 1.2], gap="small")

    # ChatGPT chat/evaluation page.
    with col1:
        model_card(
            "ChatGPT",
            "Strong general-purpose model",
            "gpt_card",
            "pages/chatgpt_page.py",
        )

    # Gemini chat/evaluation page.
    with col2:
        model_card(
            "Gemini",
            "Google's LLM with strong reasoning",
            "gemini_card",
            "pages/gemini_page.py",
        )

    # PLLuM chat/evaluation page.
    with col3:
        model_card(
            "PLLuM",
            "Polish-focused language model",
            "pllum_card",
            "pages/pllum_page.py",
        )

    # Dataset-based evaluation page.
    with col4:
        model_card(
            "Models evaluation",
            "Models evaluation through datasets",
            "evaluation_card",
            "pages/evaluation_page.py",
        )


def statistics():
    """
    Render aggregated evaluation statistics.

    For each model, the function calculates average scores
    for each metric and displays them using Streamlit metrics
    and progress bars.
    """

    st.write("## 📊 Session Statistics")

    # Mapping between internal model identifiers and display names.
    models = {
        "chatgpt": "ChatGPT",
        "gemini": "Gemini",
        "pllum": "PLLuM",
    }

    # Create one statistics column per model.
    cols = st.columns(3)

    # Retrieve all saved evaluation results from the backend.
    all_data = retrieve_evaluation_results()["results"]

    # Display statistics for each model.
    for col, (model_key, model_name) in zip(cols, models.items()):
        with col:

            # Filter stored results for the current model.
            model_data = [d for d in all_data if d["model"] == model_key]

            st.subheader(model_name)

            # Calculate and display statistics for each metric.
            for metric in ["exact", "keywords", "rouge_keywords"]:

                # Select only records matching the current metric.
                metric_data = [d for d in model_data if d["metric"] == metric]

                count = len(metric_data)

                # Compute average score.
                avg = sum(d["score"] for d in metric_data) / count if count else 0.0

                # Display metric average and number of evaluations.
                st.metric(
                    label=metric.replace("_", " ").title(),
                    value=f"{avg:.3f}",
                    delta=f"{count} evals",
                )

                # Display visual progress bar for average score.
                st.progress(min(avg, 1.0))


# Render home page introduction.
intro()

st.divider()

# Render saved evaluation statistics.
statistics()