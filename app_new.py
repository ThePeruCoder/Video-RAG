import os
import re
import time
import html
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
    page_title="Research Desk — Video & Document Intelligence",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─── Session State Init ──────────────────────────────────────────────────────────
# Existing keys are preserved exactly. "ui_dark_mode" and "video_seek" are
# purely presentational additions.
for key, default in {
    "result": None,
    "document_result": None,
    "chat_history": [],
    "document_chat_history": [],
    "processing": False,
    "pipeline_done": False,
    "pipeline_steps": {},
    "ui_dark_mode": False,
    "video_seek": 0,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ─── Theme & Styling ────────────────────────────────────────────────────────────
LIGHT = {
    "bg": "#F4EDE0", "surface": "#FBF7EE", "surface2": "#EFE6D3",
    "border": "#DCCFB6", "ink": "#221C15", "muted": "#6E6355",
    "accent": "#B4532A", "accent_ink": "#8F3E1C",
    "accent_soft": "rgba(180,83,42,0.12)", "on_accent": "#FFF8EE",
    "ok": "#4F6B3A", "err": "#A63A2B", "glow": "rgba(180,83,42,0.07)",
    "shadow": "0 1px 0 rgba(34,28,21,0.04), 0 10px 28px -14px rgba(34,28,21,0.22)",
    "scheme": "light",
}
DARK = {
    "bg": "#14100C", "surface": "#1C1711", "surface2": "#262019",
    "border": "#3A3025", "ink": "#EEE5D3", "muted": "#A39784",
    "accent": "#E08A57", "accent_ink": "#F0A878",
    "accent_soft": "rgba(224,138,87,0.16)", "on_accent": "#1A120A",
    "ok": "#9DB87F", "err": "#E58A78", "glow": "rgba(224,138,87,0.07)",
    "shadow": "0 1px 0 rgba(0,0,0,0.3), 0 10px 28px -14px rgba(0,0,0,0.6)",
    "scheme": "dark",
}

_palette = DARK if st.session_state.ui_dark_mode else LIGHT
_root_vars = (
    ":root{"
    f"--bg:{_palette['bg']};--surface:{_palette['surface']};"
    f"--surface-2:{_palette['surface2']};--border:{_palette['border']};"
    f"--ink:{_palette['ink']};--muted:{_palette['muted']};"
    f"--accent:{_palette['accent']};--accent-ink:{_palette['accent_ink']};"
    f"--accent-soft:{_palette['accent_soft']};--on-accent:{_palette['on_accent']};"
    f"--ok:{_palette['ok']};--err:{_palette['err']};--glow:{_palette['glow']};"
    f"--shadow:{_palette['shadow']};color-scheme:{_palette['scheme']};"
    "}"
)

_STATIC_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,400;0,9..144,500;0,9..144,600;1,9..144,400&family=Inter:wght@400;500;600&display=swap');

html, body, .stApp, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--ink) !important;
    font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
.stApp {
    background-image: radial-gradient(ellipse 70% 40% at 15% -5%, var(--glow), transparent 70%) !important;
}
[data-testid="stHeader"] { background: transparent !important; }
.block-container { max-width: 1280px; padding-top: 2.2rem; padding-bottom: 5rem; }

/* Typography */
h1, h2, h3, h4, h5, h6 {
    font-family: 'Fraunces', Georgia, serif !important;
    color: var(--ink) !important;
    font-weight: 500 !important;
    letter-spacing: -0.01em;
}
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] td,
[data-testid="stMarkdownContainer"] th { color: var(--ink); line-height: 1.7; }
[data-testid="stMarkdownContainer"] a { color: var(--accent-ink) !important; }
label, [data-testid="stWidgetLabel"] p { color: var(--muted) !important; font-size: 0.82rem !important; }
[data-testid="stCaptionContainer"], .stCaption { color: var(--muted) !important; }
hr { border: none !important; border-top: 1px solid var(--border) !important; margin: 1.5rem 0 !important; }
:focus-visible { outline: 2px solid var(--accent) !important; outline-offset: 2px; }

/* Masthead */
.masthead { margin-bottom: 0.9rem; }
.eyebrow {
    font-size: 0.7rem; font-weight: 600; letter-spacing: 0.18em;
    text-transform: uppercase; color: var(--accent-ink); margin-bottom: 0.55rem;
}
.display {
    font-family: 'Fraunces', Georgia, serif; font-weight: 500;
    font-size: clamp(1.9rem, 4.2vw, 3rem); line-height: 1.12;
    letter-spacing: -0.02em; color: var(--ink); overflow-wrap: anywhere;
}
.deck { margin-top: 0.7rem; color: var(--muted); font-size: 1rem; max-width: 60ch; line-height: 1.6; }
.rule { height: 1px; background: var(--border); margin: 1.2rem 0 1.6rem; position: relative; }
.rule::after { content: ''; position: absolute; left: 0; top: -1px; width: 56px; height: 3px; background: var(--accent); }

/* Section headings */
.section-head {
    display: flex; align-items: baseline; gap: 0.6rem;
    font-family: 'Fraunces', Georgia, serif; font-size: 1.25rem; font-weight: 500;
    color: var(--ink); margin: 1.6rem 0 0.6rem;
}
.section-head small {
    font-family: 'Inter', sans-serif; font-size: 0.68rem; font-weight: 600;
    letter-spacing: 0.16em; text-transform: uppercase; color: var(--muted);
}
.section-head:first-child { margin-top: 0.4rem; }

/* Bordered containers act as paper cards */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--surface);
    border-color: var(--border) !important;
    border-radius: 12px !important;
    box-shadow: var(--shadow);
}
[data-testid="stForm"] {
    background: var(--surface) !important; border: 1px solid var(--border) !important;
    border-radius: 12px !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"] { padding-top: 1.4rem; }
.wordmark {
    font-family: 'Fraunces', Georgia, serif; font-size: 1.7rem; font-weight: 500;
    letter-spacing: -0.02em; line-height: 1; color: var(--ink);
}
.wordmark em { color: var(--accent); font-style: italic; margin-left: 0.25rem; }
.wordmark-sub { margin-top: 0.45rem; font-size: 0.72rem; letter-spacing: 0.12em; text-transform: uppercase; color: var(--muted); }
.side-label {
    font-size: 0.68rem; font-weight: 600; letter-spacing: 0.16em;
    text-transform: uppercase; color: var(--muted); margin: 1.1rem 0 0.35rem;
}

/* Inputs */
.stTextInput input, .stTextArea textarea, [data-baseweb="select"] > div, [data-baseweb="input"] {
    background: var(--surface-2) !important;
    border-color: var(--border) !important;
    color: var(--ink) !important;
    border-radius: 8px !important;
}
.stTextInput input::placeholder { color: var(--muted) !important; opacity: 0.8; }
.stTextInput input:focus { border-color: var(--accent) !important; box-shadow: 0 0 0 2px var(--accent-soft) !important; }
[data-testid="stFileUploaderDropzone"] {
    background: var(--surface-2) !important; border: 1px dashed var(--border) !important; border-radius: 10px !important;
}
[data-testid="stFileUploaderDropzone"] * { color: var(--muted) !important; }
[data-testid="stFileUploaderDropzone"] button { color: var(--ink) !important; }

/* Buttons */
.stApp .stButton > button, .stApp [data-testid="stFormSubmitButton"] > button, .stApp .stDownloadButton > button {
    border-radius: 8px; font-family: 'Inter', sans-serif; font-weight: 600;
    font-size: 0.86rem; padding: 0.5rem 1.1rem; transition: background 0.15s, border-color 0.15s, transform 0.15s;
}
.stApp [data-testid="stBaseButton-primary"], .stApp button[kind="primary"], .stApp button[kind="primaryFormSubmit"] {
    background: var(--accent) !important; border: 1px solid var(--accent) !important;
}
.stApp [data-testid="stBaseButton-primary"], .stApp [data-testid="stBaseButton-primary"] *,
.stApp button[kind="primary"], .stApp button[kind="primary"] *,
.stApp button[kind="primaryFormSubmit"], .stApp button[kind="primaryFormSubmit"] * { color: var(--on-accent) !important; }
.stApp [data-testid="stBaseButton-primary"]:hover, .stApp button[kind="primary"]:hover { filter: brightness(1.08); transform: translateY(-1px); }
.stApp [data-testid="stBaseButton-secondary"], .stApp button[kind="secondary"], .stApp button[kind="secondaryFormSubmit"] {
    background: transparent !important; border: 1px solid var(--border) !important;
}
.stApp [data-testid="stBaseButton-secondary"], .stApp [data-testid="stBaseButton-secondary"] *,
.stApp button[kind="secondary"], .stApp button[kind="secondary"] * { color: var(--ink) !important; }
.stApp [data-testid="stBaseButton-secondary"]:hover, .stApp button[kind="secondary"]:hover {
    border-color: var(--accent) !important; background: var(--accent-soft) !important;
}
/* Timestamp chips */
[class*="st-key-ts_"] button, [class*="st-key-seg_"] button, [class*="st-key-vis_"] button {
    padding: 0.2rem 0.5rem !important; min-height: 0 !important; font-variant-numeric: tabular-nums;
    border-radius: 999px !important; font-size: 0.78rem !important;
}
[class*="st-key-ts_"] button *, [class*="st-key-seg_"] button *, [class*="st-key-vis_"] button * { color: var(--accent-ink) !important; }
[class*="st-key-ts_"] button, [class*="st-key-seg_"] button, [class*="st-key-vis_"] button { background: var(--accent-soft) !important; border-color: transparent !important; }

/* Tabs */
[data-baseweb="tab-list"] { gap: 0.4rem; border-bottom: 1px solid var(--border); }
[data-baseweb="tab"] { background: transparent !important; }
[data-baseweb="tab"] p { color: var(--muted) !important; font-weight: 500; font-size: 0.92rem; }
[data-baseweb="tab"][aria-selected="true"] p { color: var(--ink) !important; font-weight: 600; }
[data-baseweb="tab-highlight"] { background: var(--accent) !important; height: 2px !important; }
[data-baseweb="tab-border"] { background: transparent !important; }

/* Expanders, alerts, chat */
[data-testid="stExpander"] { background: var(--surface); border: 1px solid var(--border) !important; border-radius: 10px !important; }
[data-testid="stExpander"] summary p { color: var(--ink) !important; font-weight: 500; }
[data-testid="stAlert"] {
    background: var(--surface-2) !important; border: 1px solid var(--border) !important;
    border-radius: 10px !important; color: var(--ink) !important;
}
[data-testid="stAlert"] * { color: var(--ink) !important; }
[data-testid="stChatMessage"] {
    background: var(--surface) !important; border: 1px solid var(--border);
    border-radius: 12px; padding: 0.9rem 1rem; margin-bottom: 0.75rem;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { background: var(--surface-2) !important; }
[data-testid="stChatMessageAvatarUser"] { background: var(--ink) !important; }
[data-testid="stChatMessageAvatarAssistant"] { background: var(--accent) !important; }
[data-testid="stChatMessage"] code {
    background: var(--accent-soft) !important; color: var(--accent-ink) !important;
    border-radius: 999px; padding: 0.08rem 0.55rem; font-family: 'Inter', sans-serif !important;
    font-size: 0.8em; font-weight: 600; font-variant-numeric: tabular-nums; white-space: nowrap;
}
[data-testid="stSpinner"] * { color: var(--muted) !important; }

/* Video */
[data-testid="stVideo"], video { border-radius: 10px; }
[data-testid="stVideo"] { border: 1px solid var(--border); box-shadow: var(--shadow); overflow: hidden; background: #000; }
[data-testid="stColumn"]:has(.sticky-anchor), [data-testid="column"]:has(.sticky-anchor) {
    position: sticky; top: 3.75rem; align-self: flex-start;
}
.now-playing {
    display: flex; align-items: center; gap: 0.6rem; margin: 0.7rem 0 0.2rem;
    font-size: 0.82rem; color: var(--muted);
}
.now-playing b { color: var(--accent-ink); font-variant-numeric: tabular-nums; }
.pulse-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--accent); flex-shrink: 0; }

/* Stats */
.stats { display: flex; gap: 1.6rem; flex-wrap: wrap; margin: 0.4rem 0 0.2rem; }
.stat { display: flex; flex-direction: column; }
.stat-n { font-family: 'Fraunces', Georgia, serif; font-size: 2rem; line-height: 1.1; color: var(--ink); font-variant-numeric: tabular-nums; }
.stat-l { font-size: 0.68rem; letter-spacing: 0.14em; text-transform: uppercase; color: var(--muted); margin-top: 0.25rem; }

/* Document sheet */
.sheet {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 1.4rem 1.4rem 1.2rem; box-shadow: var(--shadow);
}
.sheet-kind { font-size: 0.68rem; font-weight: 600; letter-spacing: 0.16em; text-transform: uppercase; color: var(--accent-ink); }
.sheet-name { font-family: 'Fraunces', Georgia, serif; font-size: 1.3rem; line-height: 1.25; margin: 0.4rem 0 1rem; overflow-wrap: anywhere; color: var(--ink); }
.sheet-row { display: flex; justify-content: space-between; gap: 1rem; padding: 0.55rem 0; border-top: 1px solid var(--border); font-size: 0.84rem; color: var(--muted); }
.sheet-row b { color: var(--ink); font-weight: 600; font-variant-numeric: tabular-nums; text-align: right; overflow-wrap: anywhere; }
.legend { margin-top: 0.9rem; font-size: 0.8rem; color: var(--muted); line-height: 1.6; }

/* Citation chips */
.cites { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.6rem; align-items: center; }
.cites-label { font-size: 0.68rem; font-weight: 600; letter-spacing: 0.14em; text-transform: uppercase; color: var(--muted); margin-right: 0.2rem; }
.cite-chip {
    display: inline-flex; align-items: baseline; gap: 0.4rem; padding: 0.22rem 0.65rem;
    border-radius: 999px; background: var(--accent-soft); color: var(--accent-ink);
    font-size: 0.78rem; max-width: 100%;
}
.cite-chip b { font-weight: 600; font-variant-numeric: tabular-nums; white-space: nowrap; }
.cite-chip i { font-style: normal; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 24ch; }

/* Transcript */
.transcript-box {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px;
    padding: 1.1rem; font-size: 0.86rem; line-height: 1.8; max-height: 320px; overflow-y: auto;
    color: var(--muted); white-space: pre-wrap; word-break: break-word;
}
.seg-text { font-size: 0.92rem; line-height: 1.65; color: var(--ink); padding-top: 0.1rem; }
.seg-time { font-variant-numeric: tabular-nums; font-size: 0.8rem; color: var(--muted); padding-top: 0.2rem; }

/* Stepper */
.stepper { list-style: none; margin: 0.4rem 0 0; padding: 0; }
.step { display: flex; align-items: center; gap: 0.7rem; padding: 0.38rem 0; font-size: 0.86rem; color: var(--muted); }
.step-mark {
    width: 18px; height: 18px; border-radius: 50%; border: 1.5px solid var(--border);
    display: inline-flex; align-items: center; justify-content: center;
    font-size: 0.68rem; font-weight: 700; flex-shrink: 0; color: var(--on-accent);
}
.step-done { color: var(--ink); }
.step-done .step-mark { background: var(--ok); border-color: var(--ok); }
.step-active { color: var(--ink); font-weight: 600; }
.step-active .step-mark { border-color: var(--accent); background: var(--accent-soft); animation: pulse 1.4s ease-in-out infinite; }
.step-error { color: var(--err); font-weight: 600; }
.step-error .step-mark { background: var(--err); border-color: var(--err); }
@keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }
@media (prefers-reduced-motion: reduce) { .step-active .step-mark { animation: none; } }

/* Welcome / empty states */
.howto { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1rem; margin-top: 1.4rem; }
.howto-item { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 1.2rem; box-shadow: var(--shadow); }
.howto-n { font-family: 'Fraunces', Georgia, serif; font-size: 1.8rem; color: var(--accent); line-height: 1; font-style: italic; }
.howto-t { font-family: 'Fraunces', Georgia, serif; font-size: 1.1rem; margin: 0.6rem 0 0.35rem; color: var(--ink); }
.howto-d { font-size: 0.86rem; color: var(--muted); line-height: 1.6; }
.chat-empty { text-align: center; padding: 1.6rem 1rem 1rem; color: var(--muted); font-size: 0.92rem; }
.chat-empty .display-s { font-family: 'Fraunces', Georgia, serif; font-size: 1.3rem; color: var(--ink); margin-bottom: 0.4rem; }

::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }

@media (max-width: 900px) {
    .block-container { padding: 1.2rem 1rem 4rem; }
    [data-testid="stColumn"]:has(.sticky-anchor), [data-testid="column"]:has(.sticky-anchor) { position: static; }
}
"""

st.markdown(f"<style>{_root_vars}{_STATIC_CSS}</style>", unsafe_allow_html=True)


# ─── Helpers ────────────────────────────────────────────────────────────────────
VIDEO_STEPS = [
    ("audio", "Fetching video and audio"),
    ("transcript", "Transcribing speech"),
    ("title", "Writing a title"),
    ("summary", "Summarising"),
    ("extract", "Extracting actions, decisions, questions"),
    ("visual", "Reading on-screen visuals"),
    ("rag", "Indexing for questions"),
]

DOC_STEPS = [
    ("extract", "Extracting document content"),
    ("chunk", "Splitting into chunks"),
    ("index", "Embedding and indexing"),
    ("rag", "Preparing document Q&A"),
]

TS_RE = re.compile(
    r"\[(?:Timestamp:\s*)?(\d{1,3}):(\d{2})"
    r"(?:\s*[-–—]\s*(\d{1,3}):(\d{2}))?\]"
)
DOC_CITE_RE = re.compile(r"\[Document:\s*(.+?),\s*Page/Slide:\s*([^\]]+?)\]")

DOC_KINDS = {
    ".pdf": "PDF document", ".docx": "Word document", ".pptx": "Slide deck",
    ".txt": "Plain text", ".md": "Markdown",
}


def esc(value) -> str:
    return html.escape(str(value if value is not None else ""))


def H(markup: str) -> str:
    """Collapse indented HTML so Markdown never treats it as a code block."""
    return "".join(line.strip() for line in markup.strip().splitlines())


def fmt_ts(seconds) -> str:
    total = max(0, int(seconds or 0))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def as_markdown(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return "\n".join(f"- {item}" for item in value)
    return str(value)


def masthead(eyebrow: str, title: str, deck: str = ""):
    deck_html = f'<div class="deck">{esc(deck)}</div>' if deck else ""
    st.markdown(H(
        f'<div class="masthead"><div class="eyebrow">{esc(eyebrow)}</div>'
        f'<div class="display">{esc(title)}</div>{deck_html}</div>'
        '<div class="rule"></div>'
    ), unsafe_allow_html=True)


def section_head(label: str, note: str = ""):
    small = f"<small>{esc(note)}</small>" if note else ""
    st.markdown(
        H(f'<div class="section-head"><span>{esc(label)}</span>{small}</div>'),
        unsafe_allow_html=True
    )


def stepper_html(defs, states: dict, failed: str = None) -> str:
    items = []
    for key, label in defs:
        state = states.get(key, "pending")
        if key == failed:
            state = "error"
        mark = {"done": "✓", "error": "!"}.get(state, "")
        items.append(
            f'<li class="step step-{state}"><span class="step-mark">{mark}</span>'
            f'<span>{esc(label)}</span></li>'
        )
    return '<ol class="stepper">' + "".join(items) + "</ol>"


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


def render_ts_buttons(items, prefix: str, per_row: int = 5):
    if not items:
        return
    st.caption("Jump to in the video")
    for start in range(0, len(items), per_row):
        row = items[start:start + per_row]
        cols = st.columns(per_row)
        for j, (label, secs) in enumerate(row):
            cols[j].button(
                f"▶ {label}",
                key=f"ts_{prefix}_{start + j}",
                on_click=seek_to,
                args=(secs,),
                use_container_width=True,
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


def describe_visual(item) -> str:
    if not isinstance(item, dict):
        return str(item)
    for k in ("description", "visual_description", "text", "caption", "summary"):
        if item.get(k):
            return str(item[k])
    skip = {"timestamp", "path", "frame_path", "image_path", "frame"}
    return " ".join(str(v) for k, v in item.items() if k not in skip and isinstance(v, str))


def show_player(path: str, start: int):
    try:
        st.video(path, start_time=int(start), autoplay=start > 0)
    except TypeError:
        st.video(path, start_time=int(start))


def build_briefing(r: dict) -> str:
    parts = [f"# {r['title']}", "", "## Summary", as_markdown(r["summary"]), "",
             "## Action items", as_markdown(r["action_items"]), "",
             "## Key decisions", as_markdown(r["key_decisions"]), "",
             "## Open questions", as_markdown(r["open_questions"]), ""]
    return "\n".join(parts)


# ─── Sidebar ────────────────────────────────────────────────────────────────────
source = ""
uploaded_document = None

with st.sidebar:
    st.markdown(
        H('<div class="wordmark">Research<em>Desk</em></div>'
          '<div class="wordmark-sub">Video &amp; document intelligence</div>'),
        unsafe_allow_html=True
    )

    st.markdown('<div class="side-label">Workspace</div>', unsafe_allow_html=True)

    mode = st.radio(
        "Choose mode",
        ["Video", "Document"],
        horizontal=True,
        label_visibility="collapsed"
    )

    st.markdown('<div class="side-label">Source</div>', unsafe_allow_html=True)

    if mode == "Video":
        source = st.text_input(
            "Video URL or File Path",
            placeholder="https://youtube.com/watch?v=… or /path/to/video.mp4"
        )

        run_btn = st.button(
            "Analyse video",
            type="primary",
            use_container_width=True
        )

    else:
        uploaded_document = st.file_uploader(
            "Upload Document",
            type=["pdf", "docx", "pptx", "txt", "md"]
        )

        run_btn = st.button(
            "Analyse document",
            type="primary",
            use_container_width=True
        )

    if mode == "Video" and st.session_state.pipeline_done:
        st.markdown('<div class="side-label">Last analysis</div>', unsafe_allow_html=True)
        st.markdown(
            stepper_html(VIDEO_STEPS, st.session_state.pipeline_steps),
            unsafe_allow_html=True
        )

    st.markdown('<div class="side-label">Appearance</div>', unsafe_allow_html=True)
    st.toggle("Dark theme", key="ui_dark_mode")


# ─── Main header ────────────────────────────────────────────────────────────────
_show_video_result = mode == "Video" and bool(st.session_state.result)
_show_doc_result = mode == "Document" and bool(st.session_state.document_result)

if not (_show_video_result or _show_doc_result):
    if mode == "Video":
        masthead(
            "Video workspace",
            "Watch less. Understand more.",
            "Transcribe, summarise and question any video — with every answer "
            "tied to a timestamp you can jump to."
        )
    else:
        masthead(
            "Document workspace",
            "Read once. Ask anything.",
            "Upload a document and interrogate it — every answer cites the "
            "page or slide it came from."
        )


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
            st.session_state.video_seek = 0

            progress_placeholder = st.empty()
            stepper_placeholder = st.empty()

            def render_live(failed=None):
                stepper_placeholder.markdown(
                    stepper_html(
                        VIDEO_STEPS,
                        st.session_state.pipeline_steps,
                        failed
                    ),
                    unsafe_allow_html=True
                )

            def update_step(key, state):
                st.session_state.pipeline_steps[key] = state
                render_live()

            try:
                with progress_placeholder.container():
                    st.info(
                        "Analysis in progress. Long videos can take several "
                        "minutes — this page updates as each stage finishes."
                    )

                render_live()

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
                    f"Analysis complete. Indexed {visual_count} visual descriptions."
                )

                time.sleep(0.5)
                progress_placeholder.empty()

                st.rerun()

            except Exception as e:
                failed_key = None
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
                        failed_key = key
                        st.session_state.pipeline_steps[key] = "pending"

                render_live(failed_key)

                progress_placeholder.error(
                    f"Analysis stopped: {e}. Check the source and try again."
                )

    else:

        if uploaded_document is None:
            st.error("Please upload a document first.")

        else:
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

            temp_path = None

            try:
                with progress_placeholder.container():
                    st.info("Processing document…")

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
                doc_step("extract", "active")

                pages = process_document(temp_path)

                doc_step("extract", "done")

                # 2. Chunk extracted content
                doc_step("chunk", "active")

                chunked_document = chunk_document(
                    pages,
                    document_name
                )

                document_chunks = chunked_document["children"]

                if not document_chunks:
                    raise ValueError(
                        "No content could be extracted from this document."
                    )

                doc_step("chunk", "done")

                # 3. Index document chunks in Neon
                doc_step("index", "active")

                indexed_count = index_document(
                    document_id,
                    document_name,
                    chunked_document
                )

                doc_step("index", "done")

                # 4. Create independent document RAG chain
                doc_step("rag", "active")

                rag_chain = create_document_rag_chain(document_id)

                doc_step("rag", "done")

                # 5. Save document result
                st.session_state.document_result = {
                    "document_name": document_name,
                    "document_id": document_id,
                    "page_count": len(pages),
                    "chunk_count": indexed_count,
                    "rag_chain": rag_chain,
                }

                progress_placeholder.success(
                    f"Document ready. Indexed {indexed_count} chunks."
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

            finally:
                if temp_path and os.path.exists(temp_path):
                    os.unlink(temp_path)


# ─── Video Results ──────────────────────────────────────────────────────────────
if mode == "Video" and st.session_state.result:

    r = st.session_state.result
    segments = [
        s for s in (r.get("transcript_segments") or [])
        if isinstance(s, dict) and s.get("text")
    ]
    visuals = r.get("visual_descriptions") or []
    video_path = r.get("video_path")

    masthead(
        "Video workspace",
        r["title"],
        f"{len(segments)} transcript segments · {len(visuals)} on-screen notes"
    )

    left, right = st.columns([5, 6], gap="large")

    # ── Player column ───────────────────────────────────────────────────────────
    with left:
        st.markdown('<div class="sticky-anchor"></div>', unsafe_allow_html=True)

        seek = int(st.session_state.video_seek or 0)

        if video_path and (os.path.exists(str(video_path)) or str(video_path).startswith("http")):
            show_player(video_path, seek)
            if seek > 0:
                st.markdown(
                    H(f'<div class="now-playing"><span class="pulse-dot"></span>'
                      f'<span>Playing from <b>{fmt_ts(seek)}</b></span></div>'),
                    unsafe_allow_html=True
                )
            else:
                st.caption("Click any timestamp in the briefing, transcript or chat to jump the player.")
        else:
            st.warning(
                "The video file is no longer available on disk, so playback is "
                "unavailable. Timestamps are still shown for reference."
            )

        st.download_button(
            "Download briefing (.md)",
            data=build_briefing(r),
            file_name=(re.sub(r"[^A-Za-z0-9]+", "-", str(r["title"])).strip("-")[:60] or "video-briefing") + ".md",
            mime="text/markdown",
            key="download_briefing",
            use_container_width=True,
        )

    # ── Workspace column ────────────────────────────────────────────────────────
    with right:
        tab_brief, tab_chat, tab_transcript, tab_visual = st.tabs(
            ["Briefing", "Conversation", "Transcript", "On screen"]
        )

        # Briefing
        with tab_brief:
            section_head("Summary", "overview")
            with st.container(border=True):
                st.markdown(as_markdown(r["summary"]) or "_No summary was produced._")

            for label, note, field in [
                ("Action items", "to do", "action_items"),
                ("Key decisions", "agreed", "key_decisions"),
                ("Open questions", "unresolved", "open_questions"),
            ]:
                section_head(label, note)
                with st.container(border=True):
                    body = as_markdown(r[field]).strip()
                    if body:
                        st.markdown(body)
                    else:
                        st.caption("Nothing identified in this video.")

        # Conversation
        with tab_chat:
            pending_q = st.session_state.pop("_pending_video_q", None)

            render_video_chat(st.session_state.chat_history)

            def ask_video(question: str) -> bool:
                with st.chat_message("user"):
                    st.markdown(question)
                with st.chat_message("assistant"):
                    with st.spinner("Searching the transcript and on-screen notes…"):
                        try:
                            answer = ask_question(r["rag_chain"], question)
                        except Exception as e:
                            st.error(f"Couldn't get an answer: {e}")
                            return False

                st.session_state.chat_history.append({
                    "role": "user",
                    "content": question
                })
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer
                })
                return True

            if pending_q:
                if ask_video(pending_q):
                    st.rerun()

            if not st.session_state.chat_history and not pending_q:
                st.markdown(
                    H('<div class="chat-empty"><div class="display-s">Ask the video anything</div>'
                      'Questions can cover what is said or what is shown. '
                      'Answers cite timestamps you can click.</div>'),
                    unsafe_allow_html=True
                )
                for idx, prompt in enumerate([
                    "Summarise the key points of this video.",
                    "What is shown on screen?",
                ]):
                    st.button(
                        prompt,
                        key=f"suggest_video_{idx}",
                        on_click=lambda q=prompt: st.session_state.__setitem__("_pending_video_q", q),
                        use_container_width=True,
                    )

            with st.form("video_ask_form", clear_on_submit=True):
                user_input = st.text_input(
                    "Your question",
                    placeholder="What does the diagram show?",
                    label_visibility="collapsed",
                    key="video_question"
                )
                send_btn = st.form_submit_button(
                    "Ask",
                    type="primary",
                    use_container_width=True
                )

            if send_btn and user_input.strip():
                if ask_video(user_input.strip()):
                    st.rerun()

            if st.session_state.chat_history:
                if st.button(
                    "Clear conversation",
                    type="secondary",
                    key="clear_video_chat"
                ):
                    st.session_state.chat_history = []
                    st.rerun()

        # Transcript
        with tab_transcript:
            if segments:
                query = st.text_input(
                    "Search transcript",
                    placeholder="Search the transcript…",
                    label_visibility="collapsed",
                    key="transcript_filter"
                )
                indexed = [(i, s) for i, s in enumerate(segments)]
                if query.strip():
                    needle = query.strip().lower()
                    indexed = [(i, s) for i, s in indexed if needle in str(s["text"]).lower()]

                PAGE = 20
                n_pages = max(1, -(-len(indexed) // PAGE))
                if st.session_state.get("transcript_page", 0) >= n_pages:
                    st.session_state.transcript_page = 0

                page = 0
                if n_pages > 1:
                    page = st.selectbox(
                        "Segment range",
                        range(n_pages),
                        format_func=lambda p: (
                            f"Segments {p * PAGE + 1}–{min((p + 1) * PAGE, len(indexed))} "
                            f"of {len(indexed)}"
                        ),
                        key="transcript_page"
                    )

                if not indexed:
                    st.caption("No segments match your search.")

                for i, seg in indexed[page * PAGE:(page + 1) * PAGE]:
                    c1, c2 = st.columns([1, 5], gap="small")
                    with c1:
                        if seg.get("start") is not None:
                            st.button(
                                fmt_ts(seg["start"]),
                                key=f"seg_{i}",
                                on_click=seek_to,
                                args=(seg["start"],),
                                use_container_width=True,
                            )
                        else:
                            st.markdown('<div class="seg-time">—</div>', unsafe_allow_html=True)
                    with c2:
                        st.markdown(
                            f'<div class="seg-text">{esc(str(seg["text"]).strip())}</div>',
                            unsafe_allow_html=True
                        )
            else:
                st.caption("Timed segments aren't available for this video — the plain transcript is below.")

            with st.expander("Plain transcript", expanded=not segments):
                st.markdown(
                    f'<div class="transcript-box">{esc(r["transcript"])}</div>',
                    unsafe_allow_html=True
                )

        # On screen
        with tab_visual:
            if not visuals:
                st.caption("No on-screen descriptions were generated for this video.")
            for i, item in enumerate(visuals):
                ts = item.get("timestamp") if isinstance(item, dict) else None
                c1, c2 = st.columns([1, 5], gap="small")
                with c1:
                    if ts is not None:
                        st.button(
                            fmt_ts(ts),
                            key=f"vis_{i}",
                            on_click=seek_to,
                            args=(ts,),
                            use_container_width=True,
                        )
                    else:
                        st.markdown('<div class="seg-time">—</div>', unsafe_allow_html=True)
                with c2:
                    st.markdown(
                        f'<div class="seg-text">{esc(describe_visual(item))}</div>',
                        unsafe_allow_html=True
                    )


# ─── Document Results ──────────────────────────────────────────────────────────
elif mode == "Document" and st.session_state.document_result:

    r = st.session_state.document_result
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


# ─── Empty State ────────────────────────────────────────────────────────────────
elif (
    (mode == "Video" and not st.session_state.result)
    or
    (mode == "Document" and not st.session_state.document_result)
):

    if not run_btn:
        if mode == "Video":
            steps = [
                ("1", "Add a source", "Paste a supported video URL or a local file path in the sidebar."),
                ("2", "Analyse", "The video is transcribed, summarised and its on-screen visuals are described, in one pass. Long videos take a while."),
                ("3", "Ask and jump", "Every answer cites timestamps. Click one and the player jumps there."),
            ]
        else:
            steps = [
                ("1", "Upload", "Add a PDF, DOCX, PPTX, TXT or Markdown file in the sidebar."),
                ("2", "Analyse", "The text is extracted, split into chunks, embedded and indexed for this document alone."),
                ("3", "Ask and verify", "Answers cite the document and the page or slide, so you can check the source."),
            ]

        items = "".join(
            f'<div class="howto-item"><div class="howto-n">{n}</div>'
            f'<div class="howto-t">{esc(t)}</div><div class="howto-d">{esc(d)}</div></div>'
            for n, t, d in steps
        )
        st.markdown(H(f'<div class="howto">{items}</div>'), unsafe_allow_html=True)