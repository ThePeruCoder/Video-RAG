
import os
import time
import hashlib
import tempfile

import streamlit as st
from dotenv import load_dotenv

from utils.audio_processor import process_video_input
from utils.video_processor import extract_frames
from utils.document_processor import process_document
from utils.document_chunker import chunk_document

from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions
)
from core.vision_analyzer import describe_frames
from core.neon_vector_store import (
    index_visual_descriptions,
    index_document
)
from core.rag import (
    build_rag_chain,
    create_document_rag_chain,
    ask_question
)


load_dotenv()


# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Knowledge Assistant",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@300;400;500&display=swap');

:root {
    --bg: #0a0a0f;
    --surface: #111118;
    --surface-2: #1a1a25;
    --border: #2a2a3a;
    --accent: #7c3aed;
    --accent-glow: #9f67ff;
    --accent-2: #06b6d4;
    --text: #e8e8f0;
    --text-muted: #7070a0;
    --success: #10b981;
    --warning: #f59e0b;
    --danger: #ef4444;
}

html, body, [class*="css"] {
    font-family: 'JetBrains Mono', monospace;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

.stApp {
    background: var(--bg) !important;
}

.stApp::before {
    content: '';
    position: fixed;
    top: 0; left: 0;
    width: 100%; height: 100%;
    background-image:
        linear-gradient(rgba(124, 58, 237, 0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(124, 58, 237, 0.03) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none;
    z-index: 0;
}

[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] * {
    color: var(--text) !important;
}

h1, h2, h3, h4, h5, h6 {
    font-family: 'Syne', sans-serif !important;
    color: var(--text) !important;
}

.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2rem, 5vw, 3.5rem);
    font-weight: 800;
    line-height: 1.1;
    margin: 0;
    background: linear-gradient(135deg, #ffffff 0%, var(--accent-glow) 50%, var(--accent-2) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.hero-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: var(--text-muted);
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-top: 0.5rem;
}

.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s;
}

.card:hover {
    border-color: var(--accent);
}

.card::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 3px; height: 100%;
    background: linear-gradient(180deg, var(--accent), var(--accent-2));
}

.card-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.card-content {
    font-size: 0.875rem;
    line-height: 1.7;
    color: var(--text);
}

.badge {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 4px;
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}

.badge-purple {
    background: rgba(124,58,237,0.2);
    color: var(--accent-glow);
    border: 1px solid rgba(124,58,237,0.3);
}

.badge-cyan {
    background: rgba(6,182,212,0.15);
    color: var(--accent-2);
    border: 1px solid rgba(6,182,212,0.3);
}

.badge-green {
    background: rgba(16,185,129,0.15);
    color: var(--success);
    border: 1px solid rgba(16,185,129,0.3);
}

.stTextInput > div > div > input,
.stSelectbox > div > div {
    background: var(--surface-2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'JetBrains Mono', monospace !important;
}

.stTextInput > div > div > input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(124,58,237,0.2) !important;
}

.stButton > button {
    background: linear-gradient(135deg, var(--accent), #5b21b6) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.875rem !important;
    letter-spacing: 0.05em !important;
    padding: 0.6rem 1.5rem !important;
    transition: all 0.2s !important;
    text-transform: uppercase !important;
}

.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 25px rgba(124,58,237,0.4) !important;
}

.stButton > button[kind="secondary"] {
    background: var(--surface-2) !important;
    border: 1px solid var(--border) !important;
}

.status-bar {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.75rem 1rem;
    background: var(--surface-2);
    border-radius: 8px;
    margin: 0.4rem 0;
    border: 1px solid var(--border);
    font-size: 0.8rem;
}

.status-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}

.dot-active {
    background: var(--accent-glow);
    box-shadow: 0 0 8px var(--accent-glow);
    animation: pulse 1.5s infinite;
}

.dot-done {
    background: var(--success);
}

.dot-pending {
    background: var(--border);
}

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
}

.chat-container {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.25rem;
    max-height: 420px;
    overflow-y: auto;
    margin-bottom: 1rem;
}

.chat-msg {
    margin-bottom: 1rem;
    display: flex;
    flex-direction: column;
    gap: 0.2rem;
}

.chat-label {
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
}

.chat-bubble {
    display: inline-block;
    padding: 0.6rem 1rem;
    border-radius: 10px;
    font-size: 0.85rem;
    line-height: 1.6;
    max-width: 90%;
}

.user-label {
    color: var(--accent-glow);
}

.bot-label {
    color: var(--accent-2);
}

.user-bubble {
    background: rgba(124,58,237,0.15);
    border: 1px solid rgba(124,58,237,0.25);
    align-self: flex-end;
}

.bot-bubble {
    background: rgba(6,182,212,0.1);
    border: 1px solid rgba(6,182,212,0.2);
    align-self: flex-start;
}

hr {
    border: none !important;
    border-top: 1px solid var(--border) !important;
    margin: 1.5rem 0 !important;
}

.transcript-box {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1.25rem;
    font-size: 0.82rem;
    line-height: 1.8;
    max-height: 300px;
    overflow-y: auto;
    color: var(--text-muted);
    white-space: pre-wrap;
    word-break: break-word;
}

.stProgress > div > div > div {
    background: var(--accent) !important;
}

.stSpinner > div {
    border-top-color: var(--accent) !important;
}

[data-testid="stMarkdownContainer"] p {
    color: var(--text) !important;
}

label {
    color: var(--text-muted) !important;
    font-size: 0.8rem !important;
}

::-webkit-scrollbar {
    width: 5px;
    height: 5px;
}

::-webkit-scrollbar-track {
    background: var(--bg);
}

::-webkit-scrollbar-thumb {
    background: var(--border);
    border-radius: 3px;
}

::-webkit-scrollbar-thumb:hover {
    background: var(--accent);
}
</style>
""", unsafe_allow_html=True)


# ─── Session State Init ──────────────────────────────────────────────────────────
for key, default in {
    "result": None,
    "document_result": None,
    "chat_history": [],
    "document_chat_history": [],
    "processing": False,
    "pipeline_done": False,
    "pipeline_steps": {},
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ─── Helpers ────────────────────────────────────────────────────────────────────
def step_status(steps: dict, key: str) -> str:
    s = steps.get(key, "pending")

    if s == "active":
        return "dot-active"

    if s == "done":
        return "dot-done"

    return "dot-pending"


def render_step_bar(label: str, key: str, icon: str):
    css = step_status(st.session_state.pipeline_steps, key)

    st.markdown(f"""
    <div class="status-bar">
        <div class="status-dot {css}"></div>
        <span>{icon} {label}</span>
    </div>
    """, unsafe_allow_html=True)


def render_chat_history(history):
    if not history:
        return

    chat_html = '<div class="chat-container">'

    for msg in history:
        if msg["role"] == "user":
            chat_html += f"""
            <div class="chat-msg" style="align-items:flex-end">
                <span class="chat-label user-label">You</span>
                <div class="chat-bubble user-bubble">{msg['content']}</div>
            </div>
            """
        else:
            chat_html += f"""
            <div class="chat-msg" style="align-items:flex-start">
                <span class="chat-label bot-label">🤖 Assistant</span>
                <div class="chat-bubble bot-bubble">{msg['content']}</div>
            </div>
            """

    chat_html += '</div>'

    st.markdown(chat_html, unsafe_allow_html=True)


# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        '<div class="hero-title" style="font-size:1.6rem">🎬 AI<br>Knowledge</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="hero-sub">Video & Document Intelligence</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    mode = st.radio(
        "Choose mode",
        ["Video", "Document"],
        horizontal=True
    )

    st.markdown(
        '<span class="badge badge-purple">Input</span>',
        unsafe_allow_html=True
    )

    if mode == "Video":
        source = st.text_input(
            "Video URL or File Path",
            placeholder="https://youtube.com/watch?v=... or /path/to/video.mp4"
        )

        run_btn = st.button(
            "⚡  Analyse",
            use_container_width=True
        )

    else:
        uploaded_document = st.file_uploader(
            "Upload Document",
            type=["pdf", "docx", "pptx", "txt", "md"]
        )

        run_btn = st.button(
            "⚡  Analyse Document",
            use_container_width=True
        )

    if mode == "Video" and st.session_state.pipeline_done:
        st.markdown("---")

        st.markdown(
            '<span class="badge badge-green">Pipeline Status</span>',
            unsafe_allow_html=True
        )

        for step, icon, label in [
            ("audio", "🔊", "Audio Processing"),
            ("transcript", "📝", "Transcription"),
            ("title", "🏷️", "Title Generation"),
            ("summary", "📋", "Summarisation"),
            ("extract", "🔍", "Extraction"),
            ("visual", "👁️", "Visual Analysis"),
            ("rag", "🧠", "RAG Engine"),
        ]:
            render_step_bar(label, step, icon)


# ─── Main Area ──────────────────────────────────────────────────────────────────
if mode == "Video":
    page_title = "AI Video Assistant"
    page_subtitle = "Transcribe · Understand · Summarise · Chat"
else:
    page_title = "AI Document Assistant"
    page_subtitle = "Extract · Understand · Retrieve · Chat"

st.markdown(
    f'<div class="hero-title">{page_title}</div>',
    unsafe_allow_html=True
)

st.markdown(
    f'<div class="hero-sub">{page_subtitle}</div>',
    unsafe_allow_html=True
)

st.markdown("---")


# ─── Run Pipeline ───────────────────────────────────────────────────────────────
if run_btn:

    if mode == "Video":

        if not source.strip():
            st.error("Please enter a video URL or file path.")

        else:
            st.session_state.pipeline_done = False
            st.session_state.result = None
            st.session_state.chat_history = []
            st.session_state.pipeline_steps = {}

            progress_placeholder = st.empty()

            def update_step(key, state):
                st.session_state.pipeline_steps[key] = state

            try:
                with progress_placeholder.container():
                    st.info(
                        "⚙️ Pipeline running — see sidebar for live status…"
                    )

                # 1. Video download and audio extraction
                update_step("audio", "active")

                video_data = process_video_input(source)

                chunks = video_data["chunks"]
                video_path = video_data["video_path"]

                update_step("audio", "done")

                # 2. Transcription
                update_step("transcript", "active")

                transcription = transcribe_all(chunks)
                transcript = transcription["text"]

                update_step("transcript", "done")

                # 3. Text analysis
                update_step("title", "active")

                title = generate_title(transcript)

                update_step("title", "done")

                update_step("summary", "active")

                summary = summarize(transcript)

                update_step("summary", "done")

                update_step("extract", "active")

                action_items = extract_action_items(transcript)
                decisions = extract_key_decisions(transcript)
                questions = extract_questions(transcript)

                update_step("extract", "done")

                # 4. Visual analysis
                update_step("visual", "active")

                frames = extract_frames(video_path)

                print(f"Extracted {len(frames)} frames.")

                visual_descriptions = describe_frames(frames)

                print(
                    f"Generated {len(visual_descriptions)} "
                    f"visual descriptions."
                )

                update_step("visual", "done")

                # 5. Transcript indexing and RAG initialization
                update_step("rag", "active")

                rag_chain = build_rag_chain(
                    transcript,
                    transcription["segments"],
                    video_id=source
                )

                # 6. Visual indexing
                visual_count = index_visual_descriptions(
                    source,
                    visual_descriptions
                )

                update_step("rag", "done")

                # Save results
                st.session_state.result = {
                    "title": title,
                    "transcript": transcript,
                    "summary": summary,
                    "action_items": action_items,
                    "key_decisions": decisions,
                    "open_questions": questions,
                    "rag_chain": rag_chain,
                    "transcript_segments": transcription["segments"],
                    "visual_descriptions": visual_descriptions,
                    "video_path": video_path,
                }

                st.session_state.pipeline_done = True

                progress_placeholder.success(
                    f"✅ Analysis complete! "
                    f"Indexed {visual_count} visual descriptions."
                )

                time.sleep(0.5)
                progress_placeholder.empty()

                st.rerun()

            except Exception as e:
                for key in [
                    "audio",
                    "transcript",
                    "title",
                    "summary",
                    "extract",
                    "visual",
                    "rag"
                ]:
                    if st.session_state.pipeline_steps.get(key) == "active":
                        st.session_state.pipeline_steps[key] = "pending"

                progress_placeholder.error(f"❌ Error: {e}")

    else:

        if uploaded_document is None:
            st.error("Please upload a document first.")

        else:
            st.session_state.document_result = None
            st.session_state.document_chat_history = []

            progress_placeholder = st.empty()

            temp_path = None

            try:
                with progress_placeholder.container():
                    st.info("⚙️ Processing document...")

                document_name = uploaded_document.name
                document_bytes = uploaded_document.getvalue()

                document_id = hashlib.sha256(
                    document_bytes
                ).hexdigest()

                # Save upload temporarily because the processor
                # currently accepts a file path.
                suffix = os.path.splitext(document_name)[1].lower()

                with tempfile.NamedTemporaryFile(
                    suffix=suffix,
                    delete=False
                ) as temp_file:
                    temp_file.write(document_bytes)
                    temp_path = temp_file.name

                # 1. Extract document content
                progress_placeholder.info(
                    "📄 Extracting document content..."
                )

                pages = process_document(temp_path)

                # 2. Chunk extracted content
                progress_placeholder.info(
                    "✂️ Splitting document into chunks..."
                )

                chunked_document = chunk_document(
                    pages,
                    document_name
                )

                document_chunks = chunked_document["children"]
                
                if not document_chunks:
                    raise ValueError(
                        "No content could be extracted from this document."
                    )

                # 3. Index document chunks in Neon
                progress_placeholder.info(
                    "🧠 Generating embeddings and indexing in Neon..."
                )

                indexed_count = index_document(
                    document_id,
                    document_name,
                    chunked_document
                )

                # 4. Create independent document RAG chain
                progress_placeholder.info(
                    "🔗 Initializing document RAG..."
                )

                rag_chain = create_document_rag_chain(document_id)

                # 5. Save document result
                st.session_state.document_result = {
                    "document_name": document_name,
                    "document_id": document_id,
                    "page_count": len(pages),
                    "chunk_count": indexed_count,
                    "rag_chain": rag_chain,
                }

                progress_placeholder.success(
                    f"✅ Document ready! Indexed {indexed_count} chunks."
                )

                time.sleep(0.5)
                progress_placeholder.empty()

                st.rerun()

            except Exception as e:
                progress_placeholder.error(
                    f"❌ Document processing failed: {e}"
                )

            finally:
                if temp_path and os.path.exists(temp_path):
                    os.unlink(temp_path)


# ─── Video Results ──────────────────────────────────────────────────────────────
if mode == "Video" and st.session_state.result:

    r = st.session_state.result

    # Title banner
    st.markdown(f"""
    <div class="card">
        <div class="card-title">📌 Video Title</div>
        <div style="font-family:'Syne',sans-serif;font-size:1.4rem;font-weight:700;color:var(--text)">
            {r['title']}
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Top row: summary + transcript
    col1, col2 = st.columns([3, 2], gap="medium")

    with col1:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">📋 Summary</div>
            <div class="card-content">{r['summary']}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        with st.expander("📝 Full Transcript", expanded=False):
            st.markdown(
                f'<div class="transcript-box">{r["transcript"]}</div>',
                unsafe_allow_html=True
            )

    # Second row: action items | decisions | questions
    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">✅ Action Items</div>
            <div class="card-content">{r['action_items']}</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">🔑 Key Decisions</div>
            <div class="card-content">{r['key_decisions']}</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">❓ Open Questions</div>
            <div class="card-content">{r['open_questions']}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Video RAG Chat
    st.markdown(
        '<div style="font-family:\'Syne\',sans-serif;font-size:1.2rem;font-weight:700;margin-bottom:1rem">💬 Chat with your Video</div>',
        unsafe_allow_html=True
    )

    render_chat_history(st.session_state.chat_history)

    if not st.session_state.chat_history:
        st.markdown("""
        <div class="card" style="text-align:center;padding:2rem">
            <div style="font-size:2rem;margin-bottom:0.5rem">💬</div>
            <div style="color:var(--text-muted);font-size:0.85rem">
                Ask anything about the video's spoken or visual content.
            </div>
        </div>
        """, unsafe_allow_html=True)

    chat_col1, chat_col2 = st.columns([5, 1], gap="small")

    with chat_col1:
        user_input = st.text_input(
            "Your question",
            placeholder="What does the diagram show?",
            label_visibility="collapsed",
            key="video_question"
        )

    with chat_col2:
        send_btn = st.button(
            "Send →",
            use_container_width=True,
            key="send_video_question"
        )

    if send_btn and user_input.strip():
        with st.spinner("Thinking…"):
            answer = ask_question(
                r["rag_chain"],
                user_input.strip()
            )

        st.session_state.chat_history.append({
            "role": "user",
            "content": user_input.strip()
        })

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer
        })

        st.rerun()

    if st.session_state.chat_history:
        if st.button(
            "🗑️ Clear Chat",
            type="secondary",
            key="clear_video_chat"
        ):
            st.session_state.chat_history = []
            st.rerun()


# ─── Document Results ──────────────────────────────────────────────────────────
elif mode == "Document" and st.session_state.document_result:

    r = st.session_state.document_result

    st.markdown(f"""
    <div class="card">
        <div class="card-title">📄 Uploaded Document</div>
        <div style="font-family:'Syne',sans-serif;font-size:1.4rem;font-weight:700;color:var(--text)">
            {r['document_name']}
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="medium")

    with col1:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">📑 Extracted Pages / Slides</div>
            <div class="card-content">{r['page_count']}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="card">
            <div class="card-title">🧠 Indexed Chunks</div>
            <div class="card-content">{r['chunk_count']}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown(
        '<div style="font-family:\'Syne\',sans-serif;font-size:1.2rem;font-weight:700;margin-bottom:1rem">💬 Chat with your Document</div>',
        unsafe_allow_html=True
    )

    render_chat_history(st.session_state.document_chat_history)

    if not st.session_state.document_chat_history:
        st.markdown("""
        <div class="card" style="text-align:center;padding:2rem">
            <div style="font-size:2rem;margin-bottom:0.5rem">📄</div>
            <div style="color:var(--text-muted);font-size:0.85rem">
                Ask questions about the uploaded document.
                Answers will include document page or slide references.
            </div>
        </div>
        """, unsafe_allow_html=True)

    chat_col1, chat_col2 = st.columns([5, 1], gap="small")

    with chat_col1:
        user_input = st.text_input(
            "Your question",
            placeholder="Summarise the main concepts...",
            label_visibility="collapsed",
            key="document_question"
        )

    with chat_col2:
        send_btn = st.button(
            "Send →",
            use_container_width=True,
            key="send_document_question"
        )

    if send_btn and user_input.strip():
        with st.spinner("Searching document and generating answer..."):
            answer = ask_question(
                r["rag_chain"],
                user_input.strip()
            )

        st.session_state.document_chat_history.append({
            "role": "user",
            "content": user_input.strip()
        })

        st.session_state.document_chat_history.append({
            "role": "assistant",
            "content": answer
        })

        st.rerun()

    if st.session_state.document_chat_history:
        if st.button(
            "🗑️ Clear Chat",
            type="secondary",
            key="clear_document_chat"
        ):
            st.session_state.document_chat_history = []
            st.rerun()


# ─── Empty State ────────────────────────────────────────────────────────────────
elif (
    (mode == "Video" and not st.session_state.result)
    or
    (mode == "Document" and not st.session_state.document_result)
):

    st.markdown("")
    st.markdown("")

    _, center, _ = st.columns([1, 3, 1])

    with center:

        if mode == "Video":
            icon = "🎬"
            heading = "Ready to Analyse"
            description = (
                "Paste a supported video URL or local video file path "
                "in the sidebar, then hit Analyse to get started."
            )
            badges = """
                <span class="badge badge-purple">Transcription</span>
                <span class="badge badge-cyan">Visual Understanding</span>
                <span class="badge badge-green">Multimodal RAG</span>
            """
        else:
            icon = "📄"
            heading = "Ready to Explore Documents"
            description = (
                "Upload a PDF, DOCX, PPTX, TXT or Markdown file "
                "in the sidebar, then hit Analyse Document."
            )
            badges = """
                <span class="badge badge-purple">Text Extraction</span>
                <span class="badge badge-cyan">Document RAG</span>
                <span class="badge badge-green">Page Citations</span>
            """

        st.markdown(
            f"<div style='text-align:center; font-size:4rem'>{icon}</div>",
            unsafe_allow_html=True
        )

        st.markdown(
            f"<h2 style='text-align:center'>{heading}</h2>",
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <p style="text-align:center; color:#999; font-size:0.85rem">
                {description}
            </p>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div style="text-align:center; margin-top:2rem">
                {badges}
            </div>
            """,
            unsafe_allow_html=True
        )
