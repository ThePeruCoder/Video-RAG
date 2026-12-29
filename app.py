import streamlit as st
from dotenv import load_dotenv

from ui.document import render_document
from ui.navigation import render_navigation
from ui.theme import apply_theme
from ui.video import render_video


def initialize_state():
    for key, default in {
        "result": None,
        "document_result": None,
        "chat_history": [],
        "document_chat_history": [],
        "processing": False,
        "pipeline_done": False,
        "pipeline_steps": {},
        "video_seek": None,
    }.items():
        if key not in st.session_state:
            st.session_state[key] = default


def main():
    load_dotenv()
    st.set_page_config(
        page_title="Video & Document Search",
        page_icon="📖",
        layout="wide",
    )
    initialize_state()
    apply_theme()
    mode = render_navigation()
    if mode == "Video" and st.session_state.result:
        render_video(st.session_state.result)
    elif mode == "Document" and st.session_state.document_result:
        render_document(st.session_state.document_result)


if __name__ == "__main__":
    main()
