# ChatGPT-specific page wrapper that configures the generic chat UI.
#
# This file simply binds the generic `render_chat_page` function to the
# ChatGPT endpoint and a dedicated session key for independent session state.

from src.frontend.pages.chat_page import render_chat_page

render_chat_page(
    title="ChatGPT Evaluation Chat",
    endpoint="chatgpt",
    session_key="chatgpt"
)