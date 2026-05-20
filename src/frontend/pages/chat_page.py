# Streamlit chat UI and handlers for model interaction and evaluation.
#
# Main responsibilities:
# - Render a chat-style interface using Streamlit
# - Provide helper functions to call backend model and evaluation APIs
# - Collect user inputs (prompt, expected answer, keywords, eval types)
# - Display conversation and evaluation metrics, and persist results

import streamlit as st
import requests
from src.prompt_builder import build_prompt


def render_chat_page(title: str, endpoint: str, session_key: str):
    # Configure layout for the chat page.
    st.set_page_config(layout="wide")

    # Top area contains navigation and connection status.
    top_left, top_right = st.columns([1, 4])

    with top_left:
        # Simple navigation back to the home page.
        if st.button("Home Page"):
            st.switch_page("app.py")

    with top_right:
        # Show a small verified badge when the backend model connection is confirmed.
        verified = st.session_state.get(f"{session_key}_connection_verified", False)

        if verified:
            st.markdown(
                """
                <div style="
                    display: flex;
                    align-items: center;
                    gap: 8px;
                    color: #22c55e;
                    font-weight: 600;
                    padding-top: 8px;
                ">
                    <span style="
                        width: 12px;
                        height: 12px;
                        background-color: #22c55e;
                        border-radius: 50%;
                        display: inline-block;
                    "></span>
                    Connection verified
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Main content area is split between chat (left) and evaluation metrics (right).
    left_col, right_col = st.columns([1, 1])

    # --- Helper: call the backend model endpoint and return the response text.
    def call_model(prompt_text: str) -> str:
        res = requests.get(
            f"http://127.0.0.1:8000/{endpoint}",
            params={"prompt": prompt_text},
            timeout=120,
        )
        res.raise_for_status()
        return res.json()["response"]

    # --- Helper: call the evaluation API for a single response payload.
    def call_evaluation_api(payload: dict):
        res = requests.post(
            "http://127.0.0.1:8000/evaluate_row",
            json=payload,
            timeout=60,
        )
        res.raise_for_status()
        return res.json()
    
    # --- Helper: persist evaluation results via backend API.
    def save_evaluation_results(results: list):
        res = requests.post(
            "http://127.0.0.1:8000/save_results",
            json=results,
            timeout=60,
        )
        res.raise_for_status()
        return res.json()


    # Initialize session storage for conversation history and last response.
    if session_key not in st.session_state:
        st.session_state[session_key] = {
            "messages": [],
            "last_response": None,
        }

    with left_col:
        st.title(title)

        # Connection verification UI: users can test the configured backend model.
        with st.expander("Model connection verification", expanded=True):
            if st.button("Verify selected model", key=f"{session_key}_verify"):
                try:
                    with st.spinner("Verifying model connection..."):
                        verification = verify_model_connection(endpoint)

                    # Persist verification result in session state and rerun to update UI.
                    if verification["status"] == "connected":
                        st.session_state[f"{session_key}_connection_verified"] = True
                        st.session_state[f"{session_key}_verification_data"] = verification
                        st.rerun()
                    else:
                        st.session_state[f"{session_key}_connection_verified"] = False
                        st.session_state[f"{session_key}_verification_data"] = verification
                        st.rerun()

                except Exception as e:
                    # Surface errors to the user when verification fails.
                    st.error(f"Verification request failed: {e}")
            verification_data = st.session_state.get(f"{session_key}_verification_data")

            if verification_data:
                if verification_data["status"] == "connected":
                    st.success("Model connection verified successfully.")

                    # Show details about the verified connection.
                    st.write(f"**Model alias:** {verification_data['alias']}")
                    st.write(f"**Provider:** {verification_data['provider']}")
                    st.write(f"**Latency:** {verification_data['latency_ms']} ms")
                    st.write(f"**Response preview:** {verification_data['response_preview']}")

                else:
                    st.error("Model verification failed.")
                    st.write(verification_data)

        # Build the interactive form where the user enters a prompt and evaluation metadata.
        with st.form(f"{session_key}_form"):
            prompt = st.text_area("Prompt", height=140)

            col1, col2 = st.columns(2)

            with col1:
                # Prompt metadata: category and language.
                category = st.selectbox("Category", [
                    "Reasoning", "Coding", "Summarization", "Polish Language", "Other"
                ])
                language = st.selectbox("Language", ["pl", "en"])

            with col2:
                # Which evaluation metrics should be applied to this response.
                evaluation_type = st.multiselect(
                    "Evaluation Type",
                    ["exact", "keywords", "rouge_keywords"],
                )
                source = st.text_input("Source", value="chat")

            reference_answer = st.text_area("Reference Answer", height=80)
            required_keywords = st.text_input("Required Keywords (semicolon-separated)")
            optional_keywords = st.text_input("Optional Keywords (semicolon-separated)")

            submitted = st.form_submit_button("Generate Response")

        # When the form is submitted, build a task structure and call the model.
        if submitted and prompt.strip():
            task = {
                "task_id": "custom_chat",
                "category": category,
                "language": language,
                "prompt": prompt,
                "reference_answer": reference_answer,
                "required_keywords": [
                    kw.strip() for kw in required_keywords.split(";") if kw.strip()
                ],
                "optional_keywords": [
                    kw.strip() for kw in optional_keywords.split(";") if kw.strip()
                ],
                "evaluation_type": ";".join(evaluation_type),
                "source": source,
            }

            # Convert task metadata into a formatted prompt string for the model.
            prompt_text = build_prompt(task)

            # Add user message to the conversation history.
            st.session_state[session_key]["messages"].append({
                "role": "user",
                "content": prompt,
            })

            # Call model and capture response while showing a spinner.
            with st.spinner("Generating response..."):
                response = call_model(prompt_text)

            st.session_state[session_key]["last_response"] = response

            # Append assistant's reply to the conversation history.
            st.session_state[session_key]["messages"].append({
                "role": "assistant",
                "content": response,
            })

        st.divider()
        st.subheader("Conversation")

        # Render the stored conversation messages in chat format.
        for msg in st.session_state[session_key]["messages"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

    with right_col:
        st.title("Evaluation Metrics")

        # If there is a recent response and evaluation types selected, call evaluation API.
        if st.session_state[session_key]["last_response"] and evaluation_type:
            evaluation_score = call_evaluation_api({
                "response": st.session_state[session_key]["last_response"],
                "reference_answer": reference_answer,
                "required_keywords": required_keywords,
                "optional_keywords": optional_keywords,
                "evaluation_type": ";".join(evaluation_type),
            })

            # Display each metric returned by the evaluation service.
            for metric, score in evaluation_score.items():
                st.write(f"**{metric.capitalize()} Score:** {score}")
            
            # Save the evaluation records for each metric to the backend database.
            save_evaluation_results([{
                "model": endpoint,
                "prompt": prompt,
                "response": st.session_state[session_key]["last_response"],
                "reference_answer": reference_answer,
                "evaluation_type": ";".join(evaluation_type),
                "metric": metric,
                "score": score
            } for metric, score in evaluation_score.items()])
        else:
            st.write("Evaluation metrics will be displayed here.")


# Helper used to verify the backend model connection; keeps networking logic separate.
def verify_model_connection(model_alias: str):
    res = requests.get(
        f"http://127.0.0.1:8000/verify_model/{model_alias}",
        timeout=120,
    )
    res.raise_for_status()
    return res.json()