# PLLuM-specific page wrapper for the generic chat UI.
#
# Keeps PLLuM interactions isolated via its own session key and uses the
# same shared UI logic as other model pages for consistency.

from src.frontend.pages.chat_page import render_chat_page

render_chat_page(
    title="PLLUM Evaluation Chat",
    endpoint="pllum",
    session_key="pllum"
)