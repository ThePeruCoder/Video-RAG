import os
import time

import streamlit as st

from core.document_pipeline import run_document_pipeline
from ui.chat import doc_unit, render_document_chat
from ui.components import H, esc, masthead, section_head, stepper_html


DOC_STEPS = [
    ("extract", "Extracting document content"),
    ("chunk", "Splitting into chunks"),
    ("index", "Embedding and indexing"),
    ("rag", "Preparing document Q&A"),
]

DOC_KINDS = {
    ".pdf": "PDF document", ".docx": "Word document", ".pptx": "Slide deck",
    ".txt": "Plain text", ".md": "Markdown",
}


def analyse_document(uploaded_document):
    if uploaded_document is None:
        st.error("Please upload a document first.")
        return

    st.session_state.document_result = None
    st.session_state.document_chat_history = []

    progress_placeholder = st.empty()
    stepper_placeholder = st.empty()
    doc_states = {}

    def render_doc_live(failed=None):
        stepper_placeholder.markdown(
            stepper_html(DOC_STEPS, doc_states, failed),
            unsafe_allow_html=True
        )

    def doc_step(key, state):
        doc_states[key] = state
        render_doc_live()

    try:
        with progress_placeholder.container():
            st.info("Processing document…")

        result = run_document_pipeline(uploaded_document.name, uploaded_document.getvalue(), doc_step)
        st.session_state.document_result = result
        progress_placeholder.success(
            f"Document ready. Indexed {result['chunk_count']} chunks."
        )
        time.sleep(0.5)
        progress_placeholder.empty()
        st.rerun()

    except Exception as e:
        failed_key = next(
            (k for k, v in doc_states.items() if v == "active"),
            None
        )
        render_doc_live(failed_key)

        progress_placeholder.error(
            f"Document processing failed: {e}"
        )


def _conversation(r, unit):
    pending_q = st.session_state.pop("_pending_document_q", None)

    render_document_chat(st.session_state.document_chat_history, unit)

    def ask_document(question: str) -> bool:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching the document and writing an answer…"):
                try:
                    answer = r["rag_chain"].invoke(question)
                except Exception as e:
                    st.error(f"Couldn't get an answer: {e}")
                    return False

        st.session_state.document_chat_history.append({
            "role": "user",
            "content": question
        })
        st.session_state.document_chat_history.append({
            "role": "assistant",
            "content": answer
        })
        return True

    if pending_q:
        if ask_document(pending_q):
            st.rerun()

    if not st.session_state.document_chat_history and not pending_q:
        st.markdown(
            H('<div class="chat-empty"><div class="display-s">Ask the document anything</div>'
              f'Answers cite the {unit.lower()} they came from.</div>'),
            unsafe_allow_html=True
        )
        for idx, prompt in enumerate([
            "Summarise the main concepts.",
            "What are the key terms and their definitions?",
        ]):
            st.button(
                prompt,
                key=f"suggest_doc_{idx}",
                on_click=lambda q=prompt: st.session_state.__setitem__("_pending_document_q", q),
                use_container_width=True,
            )

    with st.form("document_ask_form", clear_on_submit=True):
        user_input = st.text_input(
            "Your question",
            placeholder="Summarise the main concepts…",
            label_visibility="collapsed",
            key="document_question"
        )
        send_btn = st.form_submit_button(
            "Ask",
            type="primary",
            use_container_width=True
        )

    if send_btn and user_input.strip():
        if ask_document(user_input.strip()):
            st.rerun()

    if st.session_state.document_chat_history:
        if st.button(
            "Clear conversation",
            type="secondary",
            key="clear_document_chat"
        ):
            st.session_state.document_chat_history = []
            st.rerun()


def render_document(r):
    name = r["document_name"]
    ext = os.path.splitext(name)[1].lower()
    unit = doc_unit(name)
    kind = DOC_KINDS.get(ext, "Document")
    density = (r["chunk_count"] / r["page_count"]) if r["page_count"] else 0

    masthead(
        "Document workspace",
        name,
        f"Ask questions below. Each answer cites the {unit.lower()} it was drawn from."
    )

    left, right = st.columns([4, 7], gap="large")

    with left:
        st.markdown('<div class="sticky-anchor"></div>', unsafe_allow_html=True)
        st.markdown(H(f"""
            <div class="sheet">
                <div class="sheet-kind">{esc(kind)}</div>
                <div class="sheet-name">{esc(name)}</div>
                <div class="stats">
                    <div class="stat"><span class="stat-n">{esc(r['page_count'])}</span><span class="stat-l">{unit}s extracted</span></div>
                    <div class="stat"><span class="stat-n">{esc(r['chunk_count'])}</span><span class="stat-l">Chunks indexed</span></div>
                </div>
                <div class="sheet-row" style="margin-top:1rem"><span>Chunks per {unit.lower()}</span><b>{density:.1f}</b></div>
                <div class="sheet-row"><span>Index ID</span><b>{esc(str(r['document_id'])[:10])}…</b></div>
                <div class="legend">Citations appear as
                    <span class="cite-chip"><b>{unit} 4</b><i>{esc(name)}</i></span>
                    under each answer, so you can find the passage in the original.</div>
            </div>
        """), unsafe_allow_html=True)

    with right:
        section_head("Conversation", "this document only")
        _conversation(r, unit)
