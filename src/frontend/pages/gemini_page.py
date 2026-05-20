# Gemini-specific page wrapper that configures the generic chat UI.
#
# This file binds `render_chat_page` to the Gemini endpoint and its own
# session key so verification and history are kept separate.

from src.frontend.pages.chat_page import render_chat_page

render_chat_page(
    title="Gemini Evaluation Chat",
    endpoint="gemini",
    session_key="gemini"
)