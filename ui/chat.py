import os

import streamlit as st

from core.rag import DOC_CITE_RE, TS_RE
from ui.components import H, esc


def seek_to(seconds):
    st.session_state.video_seek = int(seconds)


def parse_timestamps(text: str):
    """Unique (label, start_seconds) pairs found in an answer, in order."""
    found, seen = [], set()
    for m in TS_RE.finditer(text or ""):
        secs = int(m.group(1)) * 60 + int(m.group(2))
        if secs in seen:
            continue
        seen.add(secs)
        found.append((f"{m.group(1)}:{m.group(2)}", secs))
    return found


def linkify_video(text: str) -> str:
    def repl(m):
        label = f"{m.group(1)}:{m.group(2)}"
        if m.group(3):
            label += f"–{m.group(3)}:{m.group(4)}"
        return f"`▶ {label}`"
    return TS_RE.sub(repl, text or "")


def doc_unit(document_name: str) -> str:
    ext = os.path.splitext(document_name or "")[1].lower()
    return "Slide" if ext == ".pptx" else "Page"


def doc_citations(text: str, unit: str):
    found, seen = [], set()
    for m in DOC_CITE_RE.finditer(text or ""):
        name, page = m.group(1).strip(), m.group(2).strip()
        label = f"{unit} {page}" if page.isdigit() else page
        if (name, label) in seen:
            continue
        seen.add((name, label))
        found.append((name, label))
    return found


def linkify_doc(text: str, unit: str) -> str:
    def repl(m):
        page = m.group(2).strip()
        return f"`{unit} {page}`" if page.isdigit() else f"`{page}`"
    return DOC_CITE_RE.sub(repl, text or "")


def render_ts_buttons(items, prefix: str):
    if not items:
        return
    st.markdown('<div class="seek-hint">Jump to a timestamp</div>', unsafe_allow_html=True)
    with st.container(horizontal=True, gap="small"):
        for index, (label, secs) in enumerate(items):
            st.button(
                f"▶ {label}",
                key=f"ts_{prefix}_{index}",
                on_click=seek_to,
                args=(secs,),
                width="content",
            )


def render_video_chat(history):
    for i, msg in enumerate(history):
        role = "user" if msg["role"] == "user" else "assistant"
        with st.chat_message(role):
            if role == "user":
                st.markdown(msg["content"])
            else:
                st.markdown(linkify_video(msg["content"]))
                render_ts_buttons(parse_timestamps(msg["content"]), f"m{i}")


def render_document_chat(history, unit: str):
    for msg in history:
        role = "user" if msg["role"] == "user" else "assistant"
        with st.chat_message(role):
            if role == "user":
                st.markdown(msg["content"])
                continue
            st.markdown(linkify_doc(msg["content"], unit))
            cites = doc_citations(msg["content"], unit)
            if cites:
                chips = "".join(
                    f'<span class="cite-chip"><b>{esc(label)}</b><i>{esc(name)}</i></span>'
                    for name, label in cites
                )
                st.markdown(
                    H(f'<div class="cites"><span class="cites-label">Sources</span>{chips}</div>'),
                    unsafe_allow_html=True
                )
