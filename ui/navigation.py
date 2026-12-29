import os

import streamlit as st

from ui.components import stepper_html
from ui.document import analyse_document
from ui.theme import THEMES
from ui.video import analyse_video, video_steps


def line_icon(path, size=24, css=""):
    return (
        f'<svg class="{css}" aria-hidden="true" width="{size}" height="{size}" '
        'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" '
        f'stroke-linecap="round" stroke-linejoin="round"><path d="{path}"/></svg>'
    )


def welcome(video):
    heights = [
        3, 6, 4, 10, 6, 14, 8, 6, 16, 22, 9, 18, 32, 14, 10, 24,
        12, 27, 47, 21, 37, 59, 32, 16, 29, 12, 19, 8,
    ]
    bars = [
        f'<i style="height:{h}px;opacity:{(i+1)/len(heights):.2f}"></i>'
        for i, h in enumerate(heights)
    ]
    symbol = "M6 3L21 12 6 21Z" if video else "M5 2H14L19 7V22H5ZM9 11H15M9 15H15"
    title = "Watch less." if video else "Read less."
    detail = (
        "Get a summary, ask questions and jump to the exact moment in the video."
        if video else "Ask questions about a document and check answers against the original text."
    )
    st.markdown(
        f'<div class="intro"><div class="signal">{"".join(bars)}'
        f'{line_icon(symbol, 38)}{"".join(reversed(bars))}</div>'
        f'<h1>{title} <em>Understand more.</em></h1><div>{detail}</div></div>',
        unsafe_allow_html=True,
    )


def benefits(video):
    items = [
        ("M4 5H20M4 10H15M4 15H20M4 20H12", "Briefing" if video else "Document overview",
         "Review the key points." if video else "Check the page or slide count."),
        ("M3 4H21V17H10L4 21V17H3ZM8 10H9M12 10H13M16 10H17", "Ask questions",
         "Explore speech and visuals." if video else "Explore details in the text."),
        ("M12 3A9 9 0 1 0 12 21A9 9 0 1 0 12 3M12 7V12L16 14", "Timestamps",
         "Replay a cited moment.") if video else
        ("M6 3H18V21L12 17L6 21Z", "Citations", "Trace answers to a page or slide."),
    ]
    cards = "".join(
        f'<div>{line_icon(icon)}<strong>{title}</strong><span>{detail}</span></div>'
        for icon, title, detail in items
    )
    st.markdown(f'<div class="benefits">{cards}</div>', unsafe_allow_html=True)


def render_navigation():
    with st.container(key="topbar", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        logo = line_icon("M3 10V14M8 5V19M13 2V22M18 7V17M23 10V14", 34, "mark")
        st.markdown(
            f'<div class="wordmark">{logo}<span>Video &amp; Document <b>Search</b></span></div>',
            unsafe_allow_html=True, width="content",
        )
        st.selectbox(
            "Theme", list(THEMES), key="ui_theme",
            filter_mode=None, label_visibility="collapsed", width=128,
        )

    allow_local = os.getenv("VIDEO_RAG_ALLOW_LOCAL_FILES") == "1"
    source = ""
    uploaded_document = None
    with st.container(key="start"):
        intro = st.empty()
        current_mode = st.session_state.get("workspace", "Video")
        has_result = bool(st.session_state.result if current_mode == "Video" else st.session_state.document_result)
        with st.container(key="results_source" if has_result else "source_panel"):
            controls = st.columns([2, 1], vertical_alignment="center") if has_result else None
            selector = controls[0] if controls else st
            mode = selector.radio(
                "Choose workspace", ["Video", "Document"], horizontal=True, width="stretch", key="workspace",
                format_func=lambda item: ":material/movie: Video" if item == "Video" else ":material/description: Document",
                label_visibility="collapsed",
            )
            is_video = mode == "Video"
            if not has_result:
                with intro.container():
                    welcome(is_video)

            with controls[1].expander("Change source") if controls else st.container():
                if is_video:
                    field, action = (st, st) if controls else st.columns([3, 1.3], vertical_alignment="bottom")
                    source = field.text_input(
                        "Video URL or file path" if allow_local else "Video URL",
                        placeholder="YouTube link, MP4 URL or local path" if allow_local else "YouTube link or public video URL",
                        icon=":material/link:",
                    )
                else:
                    uploaded_document = st.file_uploader(
                        "Upload a document", type=["pdf", "docx", "pptx", "txt", "md"],
                        max_upload_size=20,
                    )
                    action = st
                run_btn = action.button(
                    f"Analyse {mode.lower()}", type="primary", width="stretch", icon=":material/arrow_forward:",
                )
                if is_video and st.session_state.pipeline_done:
                    st.markdown(
                        stepper_html(video_steps(st.session_state.pipeline_steps), st.session_state.pipeline_steps),
                        unsafe_allow_html=True,
                    )
        status = st.empty()
        if not has_result and not run_btn:
            with status.container():
                benefits(is_video)

    if run_btn:
        if is_video:
            analyse_video(source, allow_local, intro, status)
        else:
            analyse_document(uploaded_document)
    return mode
