import os
import re
import time
import html
import hashlib
import tempfile

import streamlit as st
from dotenv import load_dotenv

from core.neon_vector_store import index_document
from core.rag import DOC_CITE_RE, TS_RE, create_document_rag_chain, ask_question
from core.video_pipeline import release_playback, run_pipeline
from utils.document_processor import process_document
from utils.document_chunker import chunk_document


load_dotenv()


# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Video & Document Search",
    page_icon="📖",
    layout="wide",
)


# ─── Session State Init ──────────────────────────────────────────────────────────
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


# ─── Theme & Styling ────────────────────────────────────────────────────────────
LIGHT = {
    "bg": "#F6F9F9", "surface": "#FFFFFF", "surface2": "#F2F6F6",
    "border": "#D7E3E2", "ink": "#102F34", "muted": "#50696E",
    "accent": "#007568", "accent_ink": "#00665C",
    "accent_soft": "rgba(0,145,123,0.12)", "on_accent": "#FFFFFF",
    "ok": "#4F6B3A", "err": "#A63A2B", "glow": "rgba(0,145,123,0.07)",
    "shadow": "0 1px 0 rgba(10,67,64,0.04), 0 10px 28px -14px rgba(10,67,64,0.22)",
    "scheme": "light",
}
DARK = {
    "bg": "#0C181C", "surface": "#13262B", "surface2": "#1B3338",
    "border": "#305056", "ink": "#EAF6F5", "muted": "#A3BFBE",
    "accent": "#52D6BB", "accent_ink": "#88EBD8",
    "accent_soft": "rgba(62,210,183,0.16)", "on_accent": "#092621",
    "ok": "#9DB87F", "err": "#E58A78", "glow": "rgba(62,210,183,0.07)",
    "shadow": "0 1px 0 rgba(0,0,0,0.3), 0 10px 28px -14px rgba(0,0,0,0.6)",
    "scheme": "dark",
}

def palette_css(palette):
    return (
        ":root{"
        f"--bg:{palette['bg']};--surface:{palette['surface']};"
        f"--surface-2:{palette['surface2']};--border:{palette['border']};"
        f"--ink:{palette['ink']};--muted:{palette['muted']};"
        f"--accent:{palette['accent']};--accent-ink:{palette['accent_ink']};"
        f"--accent-soft:{palette['accent_soft']};--on-accent:{palette['on_accent']};"
        f"--ok:{palette['ok']};--err:{palette['err']};--glow:{palette['glow']};"
        f"--shadow:{palette['shadow']};color-scheme:{palette['scheme']};"
        "}"
    )


theme = st.session_state.get("ui_theme", "System")
_root_vars = palette_css(DARK if theme == "Dark" else LIGHT)
if theme == "System":
    _root_vars += "@media (prefers-color-scheme: dark) {" + palette_css(DARK) + "}"

_theme_paths = {
    "System": "M2 3H22V17H2ZM12 17V21M8 21H16",
    "Light": "M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l2 2m10 10 2 2M5 19l2-2M17 7l2-2",
    "Dark": "M21 13A9 9 0 1 1 11 3a7 7 0 0 0 10 10Z",
}
def icon_mask(path):
    return (
        "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' "
        "viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' "
        "stroke-linecap='round' stroke-linejoin='round'%3E"
        f"%3Cpath d='{path}'/%3E%3C/svg%3E\")"
    )


_root_vars += ":root{" + "".join(
    f"--icon-{name}:{icon_mask(path)};" for name, path in _theme_paths.items()
) + f"--theme-icon:var(--icon-{theme});--check:{icon_mask('M4 12L9 17L20 6')};}}"

_STATIC_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,400;0,9..144,500;0,9..144,600;1,9..144,400&family=Inter:wght@400;500;600&display=swap');

html, body, .stApp, [data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
    color: var(--ink) !important;
    font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
.stApp [data-testid="stAppViewContainer"], .stApp {
    background-image: radial-gradient(ellipse 70% 40% at 50% 20%, var(--glow), transparent 70%) !important;
}
[data-testid="stHeader"] { background: transparent !important; }
.block-container { max-width: 1280px; padding-top: 2.2rem; padding-bottom: 5rem; }

/* Keep rem-based typography responsive to browser font preferences. */
html { font-size:112.5% !important; }
@media (max-width:660px) {
    html { font-size:106.25% !important; }
}
.stApp .stButton button p,
.stApp [data-testid="stFormSubmitButton"] p,
.stApp [data-testid="stDownloadButton"] p { font-size:.95rem; }
.stApp [data-testid="stCaptionContainer"] p { font-size:1rem; color:var(--muted) !important; }
.stApp .stTextInput input, .stApp .stTextArea textarea { font-size:1rem; }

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
label, [data-testid="stWidgetLabel"] p { color: var(--muted) !important; font-size: 0.9rem !important; }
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
    font-family: 'Inter', sans-serif; font-size: 0.74rem; font-weight: 600;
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

/* Workspace navigation */
.st-key-topbar { border-bottom: 1px solid var(--border); padding-bottom: 1rem; }
.wordmark { display:flex; gap:9px; align-items:center; font: 600 1.2rem Inter, sans-serif; letter-spacing:-.05em; }
.wordmark b { color:var(--accent); font-weight:600; }
.mark { background:var(--accent); color:var(--on-accent); padding:6px; border-radius:10px; }
.st-key-start { max-width: 820px; margin: 0 auto; }
.intro { text-align:center; margin:clamp(1rem,5vh,4rem) auto 1rem; }
.signal { display:flex; align-items:center; justify-content:center; gap:clamp(2px,.42vw,6px); height:72px; color:var(--accent); }
.signal i { width:3px; border-radius:4px; background:currentColor; }
.signal svg {
    flex:none; margin:0 10px; padding:16px; width:62px; height:62px; box-sizing:border-box;
    background:var(--accent); color:var(--on-accent); border-radius:19px;
    box-shadow:0 0 0 7px var(--accent-soft),var(--shadow);
}
.stApp .intro h1 {
    font-size:clamp(2.1rem,5.4vw,3.45rem); line-height:1.12; letter-spacing:-.045em;
    padding:1.35rem 0 .75rem; text-wrap:balance;
}
.intro em { color:var(--accent); }
.intro div:last-child { color:var(--muted); line-height:1.6; text-wrap:balance; }
.st-key-source_panel {
    padding:clamp(1rem,2.6vw,1.7rem); background:var(--surface);
    border:1px solid var(--border); border-radius:20px; box-shadow:0 14px 42px -20px var(--glow), var(--shadow);
}
.st-key-source_panel [role="radiogroup"] {
    display:flex; width:100%; background:var(--surface-2); padding:5px; gap:4px;
    border-radius:13px; flex-wrap:nowrap;
}
.st-key-source_panel [role="radiogroup"] > * { flex:1; min-width:0; }
.st-key-source_panel [role="radiogroup"] label {
    margin:0; padding:8px 4px; border-radius:9px; cursor:pointer;
    width:100%; justify-content:center; transition:background .15s;
}
.st-key-source_panel [role="radiogroup"] label:hover { background:var(--accent-soft); }
.st-key-source_panel [role="radiogroup"] p { text-align:center; white-space:nowrap; font-size:.94rem; color:var(--muted); }
.st-key-source_panel [data-testid="stRadioOption"],
.st-key-source_panel [data-testid="stRadioOption"] > :has(p) {
    display:flex; justify-content:center; width:100%;
}
/* Hide only the decorative dot, keeping the native radio keyboard behaviour. */
.st-key-source_panel [data-testid="stRadioOption"] > :has(p) > :first-child:not(:has(p)) {
    display:none;
}
.st-key-source_panel [role="radiogroup"] label:has(:checked) {
    background:var(--surface); box-shadow:0 1px 5px #153d3926;
}
.st-key-source_panel [role="radiogroup"] label:has(:checked) p { color:var(--accent-ink); font-weight:600; }
.st-key-source_panel label:has(input:focus-visible) { outline:2px solid var(--accent); }
/* The native select remains interactive and its menu retains full labels. */
/* Keep the menu wide enough for labels while limiting the trigger to 40px. */
.st-key-ui_theme { position:relative; }
.st-key-ui_theme [data-testid="stSelectbox"] {
    opacity:0; clip-path:inset(0 0 0 calc(100% - 40px));
}
.st-key-ui_theme::before, .st-key-ui_theme::after {
    content:""; position:absolute; inset:0 0 0 auto; width:40px; pointer-events:none;
}
.st-key-ui_theme::before {
    border-radius:10px; background:var(--surface); box-shadow:inset 0 0 0 1px var(--border);
}
.st-key-ui_theme::after {
    background:var(--ink); mask:var(--theme-icon) center / 19px 19px no-repeat;
}
.st-key-ui_theme:hover::after { background:var(--accent); }
.st-key-ui_theme:focus-within::before { outline:2px solid var(--accent); outline-offset:2px; }
/* Streamlit renders the options in a portal outside the header. */
[data-testid="stSelectboxVirtualDropdown"]:has([aria-label="Theme"]) {
    background:var(--surface) !important; border:1px solid var(--border) !important;
    border-radius:14px !important; padding:0 !important; overflow:hidden;
    box-shadow:var(--shadow);
}
[role="listbox"][aria-label="Theme"] {
    background:transparent !important; padding:2px 0 !important;
}
[aria-label="Theme"] [role="option"] {
    display:flex !important; align-items:center; gap:8px; height:36px; min-height:36px;
    padding:0 12px !important; margin:0 !important; border-radius:0 !important;
    color:var(--ink) !important; background:transparent !important; font:15px Inter,sans-serif;
}
[aria-label="Theme"] [role="option"] * {
    color:inherit !important; font:inherit !important; padding:0 !important; background:transparent !important;
}
[aria-label="Theme"] [role="option"]:is(:hover,[data-focused]) { background:var(--accent-soft) !important; }
[aria-label="Theme"] [role="option"][aria-selected="true"] { color:var(--accent) !important; }
[aria-label="Theme"] [role="option"]:nth-child(1) { --row-icon:var(--icon-System); }
[aria-label="Theme"] [role="option"]:nth-child(2) { --row-icon:var(--icon-Light); }
[aria-label="Theme"] [role="option"]:nth-child(3) { --row-icon:var(--icon-Dark); }
[aria-label="Theme"] [role="option"]::before,
[aria-label="Theme"] [role="option"][aria-selected="true"]::after {
    content:""; flex:0 0 16px; height:16px; background:currentColor;
    mask:var(--row-icon) center / contain no-repeat;
}
[aria-label="Theme"] [role="option"][aria-selected="true"]::after {
    margin-left:auto; mask-image:var(--check);
}
.st-key-source_panel button[kind="primary"] {
    min-height:52px; border-radius:12px !important; box-shadow:0 4px 10px var(--accent-soft);
}
.st-key-source_panel .stTextInput [data-baseweb="input"],
.st-key-source_panel .stTextInput [data-testid="stTextInputRootElement"] {
    min-height:52px; border-radius:12px !important; color:var(--muted);
    background:var(--surface-2) !important; border:1px solid var(--border) !important;
}
.st-key-source_panel .stTextInput input { min-height:50px; border:0 !important; box-shadow:none !important; }
.st-key-source_panel .stTextInput :is([data-baseweb="input"],[data-testid="stTextInputRootElement"]):focus-within {
    border-color:var(--accent) !important; box-shadow:0 0 0 3px var(--accent-soft);
}
.benefits { display:grid; grid-template-columns:repeat(3,1fr); margin:1.4rem 0; }
.benefits > div { padding:0 clamp(1rem,2vw,1.7rem); }
.benefits > div + div { border-left:1px solid var(--border); }
.benefits svg {
    display:block; color:var(--accent); margin-bottom:.85rem; background:var(--accent-soft);
    width:38px; height:38px; padding:9px; box-sizing:border-box; border-radius:12px;
}
.benefits strong { display:block; font-size:.96rem; margin-bottom:.35rem; }
.benefits span { display:block; font-size:.94rem; line-height:1.55; color:var(--muted); }
@media (max-width:660px) {
    .benefits { grid-template-columns:1fr; gap:1.2rem; }
    .benefits > div { padding:0 .5rem; }
    .benefits > div + div { border:0; }
    .benefits svg { float:left; margin:3px 14px 0 0; }
    .benefits span { margin-left:52px; }
    .intro em { display:block; }
    .signal i:nth-of-type(even) { display:none; }
    .wordmark { font-size:1rem; gap:6px; line-height:1.15; }
    .st-key-topbar { flex-wrap:nowrap !important; }
    .st-key-source_panel [role="radiogroup"] p { font-size:.84rem; }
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
    border-radius: 999px !important; font-size: 0.95rem !important;
}
[class*="st-key-ts_"] button *, [class*="st-key-seg_"] button *, [class*="st-key-vis_"] button * { color: var(--accent-ink) !important; }
[class*="st-key-ts_"] button, [class*="st-key-seg_"] button, [class*="st-key-vis_"] button { background: var(--accent-soft) !important; border-color: transparent !important; }

/* Keep secondary video controls close to the reading size. */
.st-key-analysis_status p, .st-key-results_source [role="radiogroup"] p,
.stApp [data-testid="stExpander"] summary p, .stApp [role="tab"] p {
    font-size:1rem;
}
.stTabs [data-testid="stChatMessage"] code { font-size:.94em; }
.stTabs [data-testid="stChatMessage"] button p { white-space:nowrap; }

/* Results */
.stTabs [role="tablist"] { gap:1rem; border-color:var(--border); }
.stTabs [role="tab"] p { color:var(--muted); font-weight:500; }
.stTabs [role="tab"][aria-selected="true"] p { color:var(--accent-ink); font-weight:600; }
.stTabs [role="tab"][aria-selected="true"] .react-aria-SelectionIndicator { background-color:var(--accent) !important; }
.st-key-start:has(.st-key-results_source) { max-width:100%; }
.st-key-results_source { padding:.4rem 0; }
.st-key-results_source [role="radiogroup"] { gap:1rem; }
.st-key-results_source [data-testid="stRadioOption"] > :has(p) > :first-child:not(:has(p)) { display:none; }
.st-key-results_source label:has(:checked) p { color:var(--accent); font-weight:600; }
.st-key-results_source label:has(input:focus-visible) { outline:2px solid var(--accent); }
.video-title { border-bottom:1px solid var(--border); padding-bottom:1rem; }
.stApp .video-title h1 { font-size:clamp(1.5rem,3vw,2.1rem); line-height:1.2; padding:0 0 .35rem; overflow-wrap:anywhere; }
.video-title .video-meta { color:var(--muted); font-size:1rem; }
.st-key-analysis_status { padding:1rem; border-radius:12px; background:var(--surface); }
.st-key-analysis_status [role="progressbar"] > div > div { background:var(--accent); }
[class*="st-key-moment_"] { flex-wrap:nowrap !important; }
[class*="st-key-moment_"] > :has(.seg-text) { min-width:0; flex:1 1 0; overflow-wrap:anywhere; }
[class*="st-key-moment_"] { border-left:2px solid var(--border); padding:.55rem .65rem; }
[class*="st-key-moment_"]:has(.selected-moment) { border-color:var(--accent); background:var(--accent-soft); border-radius:0 10px 10px 0; }
[class*="st-key-moment_"]:has(.selected-moment) button { box-shadow:inset 0 0 0 1px var(--accent); }
.st-key-timeline .seg-text { position:relative; }
.st-key-timeline .seg-text::before { content:""; position:absolute; width:7px; height:7px; background:var(--accent); border-radius:50%; top:.65rem; left:-.75rem; }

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
.seek-hint { color:var(--muted); font-size:1rem; line-height:1.5; }
.now-playing {
    display: flex; align-items: center; gap: 0.6rem; margin: 0.7rem 0 0.2rem;
    font-size: 1rem; color: var(--muted);
}
.now-playing b { color: var(--accent-ink); font-variant-numeric: tabular-nums; }
.pulse-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--accent); flex-shrink: 0; }

/* Stats */
.stats { display: flex; gap: 1.6rem; flex-wrap: wrap; margin: 0.4rem 0 0.2rem; }
.stat { display: flex; flex-direction: column; }
.stat-n { font-family: 'Fraunces', Georgia, serif; font-size: 2rem; line-height: 1.1; color: var(--ink); font-variant-numeric: tabular-nums; }
.stat-l { font-size: 0.74rem; letter-spacing: 0.14em; text-transform: uppercase; color: var(--muted); margin-top: 0.25rem; }

/* Document sheet */
.sheet {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 1.4rem 1.4rem 1.2rem; box-shadow: var(--shadow);
}
.sheet-kind { font-size: 0.74rem; font-weight: 600; letter-spacing: 0.16em; text-transform: uppercase; color: var(--accent-ink); }
.sheet-name { font-family: 'Fraunces', Georgia, serif; font-size: 1.3rem; line-height: 1.25; margin: 0.4rem 0 1rem; overflow-wrap: anywhere; color: var(--ink); }
.sheet-row { display: flex; justify-content: space-between; gap: 1rem; padding: 0.55rem 0; border-top: 1px solid var(--border); font-size: 0.84rem; color: var(--muted); }
.sheet-row b { color: var(--ink); font-weight: 600; font-variant-numeric: tabular-nums; text-align: right; overflow-wrap: anywhere; }
.legend { margin-top: 0.9rem; font-size: 0.8rem; color: var(--muted); line-height: 1.6; }

/* Citation chips */
.cites { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.6rem; align-items: center; }
.cites-label { font-size: 0.74rem; font-weight: 600; letter-spacing: 0.14em; text-transform: uppercase; color: var(--muted); margin-right: 0.2rem; }
.cite-chip {
    display: inline-flex; align-items: baseline; gap: 0.4rem; padding: 0.22rem 0.65rem;
    border-radius: 999px; background: var(--accent-soft); color: var(--accent-ink);
    font-size: 0.86rem; max-width: 100%;
}
.cite-chip b { font-weight: 600; font-variant-numeric: tabular-nums; white-space: nowrap; }
.cite-chip i { font-style: normal; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 24ch; }

/* Transcript */
.transcript-box {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px;
    padding: 1.1rem; font-size: 1rem; line-height: 1.8; max-height: 320px; overflow-y: auto;
    color: var(--muted); white-space: pre-wrap; word-break: break-word;
}
.seg-text { font-size: 1rem; line-height: 1.65; color: var(--ink); padding-top: 0.1rem; }
.seg-time { font-variant-numeric: tabular-nums; font-size: 0.8rem; color: var(--muted); padding-top: 0.2rem; }

/* Stepper */
.stepper { list-style: none; margin: 0.4rem 0 0; padding: 0; }
.step { display: flex; align-items: center; gap: 0.7rem; padding: 0.38rem 0; font-size: 0.86rem; color: var(--muted); }
.step-mark {
    width: 18px; height: 18px; border-radius: 50%; border: 1.5px solid var(--border);
    display: inline-flex; align-items: center; justify-content: center;
    font-size: 0.74rem; font-weight: 700; flex-shrink: 0; color: var(--on-accent);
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
.chat-empty { text-align: center; padding: 1.6rem 1rem 1rem; color: var(--muted); font-size: 1rem; }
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

YOUTUBE_STEPS = [
    ("youtube", "Analysing speech and visuals with Gemini"),
    *[(key, label) for key, label in VIDEO_STEPS if key in {"title", "summary", "extract", "rag"}],
]


def video_steps(states):
    return YOUTUBE_STEPS if "youtube" in states else VIDEO_STEPS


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


def describe_visual(item) -> str:
    if not isinstance(item, dict):
        return str(item)
    for k in ("description", "visual_description", "text", "caption", "summary"):
        if item.get(k):
            return str(item[k])
    skip = {"timestamp", "path", "frame_path", "image_path", "frame"}
    return " ".join(str(v) for k, v in item.items() if k not in skip and isinstance(v, str))


def show_player(path: str, start: int):
    # Streamlit converts canonical YouTube watch URLs to embedded players.
    try:
        st.video(path, start_time=int(start), autoplay=start > 0)
    except TypeError:
        st.video(path, start_time=int(start))


def briefing_sections(result):
    yield "Summary", as_markdown(result["summary"]).strip() or "_No summary was produced._"
    for label, field in [
        ("Action items", "action_items"),
        ("Key decisions", "key_decisions"),
        ("Open questions", "open_questions"),
    ]:
        body = as_markdown(result[field]).strip()
        if body and not re.fullmatch(
            r"No (action items|key points|key decisions|open questions) found",
            body.strip(" -*.").strip(), re.I,
        ):
            yield label, body


def build_briefing(r: dict) -> str:
    parts = [f"# {r['title']}"]
    parts.extend(f"## {label}\n{body}" for label, body in briefing_sections(r))
    return "\n\n".join(parts) + "\n"


def timestamp_row(key, timestamp, text):
    selected = timestamp is not None and st.session_state.video_seek == int(timestamp)
    with st.container(key=f"moment_{key}", horizontal=True, vertical_alignment="top"):
        if timestamp is not None:
            st.button(fmt_ts(timestamp), key=key, on_click=seek_to, args=(timestamp,), width=96)
        style = "seg-text selected-moment" if selected else "seg-text"
        st.markdown(f'<div class="{style}">{esc(text)}</div>', unsafe_allow_html=True)


def suggested_questions(title, segments, visuals):
    if segments:
        subject = str(title).strip()
        if len(subject) > 80:
            subject = subject[:80].rsplit(" ", 1)[0] + "…"
        yield f"What are the main points in “{subject}”?"
    timed = [item["timestamp"] for item in visuals if isinstance(item, dict) and item.get("timestamp") is not None]
    if timed:
        yield f"What is happening on screen at {fmt_ts(timed[len(timed) // 2])}?"
    elif segments:
        yield "Which moments best illustrate the main point?"
    if not segments:
        yield "How does the scene change from start to finish?"


# ─── Workspace ───────────────────────────────────────────────────────────────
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


with st.container(key="topbar", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
    logo = line_icon("M3 10V14M8 5V19M13 2V22M18 7V17M23 10V14", 34, "mark")
    st.markdown(
        f'<div class="wordmark">{logo}<span>Video &amp; Document <b>Search</b></span></div>',
        unsafe_allow_html=True, width="content",
    )
    st.selectbox(
        "Theme", list(_theme_paths), key="ui_theme",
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


# ─── Run Pipeline ───────────────────────────────────────────────────────────────
if run_btn:

    if mode == "Video":

        if not source.strip():
            st.error("Please enter a video URL or file path." if allow_local else "Please enter a video URL.")

        else:
            st.session_state.pipeline_done = False
            release_playback(st.session_state.result)
            st.session_state.result = None
            st.session_state.chat_history = []
            st.session_state.pipeline_steps = {}
            st.session_state.video_seek = None

            intro.empty()
            with status.container(key="analysis_status"):
                progress_placeholder = st.empty()

            def update_step(key, state):
                states = st.session_state.pipeline_steps
                states[key] = state
                steps = video_steps(states)
                completed = sum(states.get(k) == "done" for k, _ in steps)
                label = dict(steps).get(key, "Analysing video")
                progress_placeholder.progress(
                    completed / len(steps),
                    text=f"{label} · {completed} of {len(steps)} stages complete",
                )

            try:
                result = run_pipeline(source, update_step, allow_local=allow_local)
                st.session_state.result = result
                visual_count = result["visual_count"]
                st.session_state.pipeline_done = True

                progress_placeholder.success(
                    f"Analysis complete. Indexed {visual_count} visual descriptions."
                )

                time.sleep(0.5)
                progress_placeholder.empty()

                st.rerun()

            except Exception as e:
                detail = str(e).rstrip(".")
                if "Temporary failure in name resolution" in detail:
                    detail = "The server could not reach an analysis service"
                progress_placeholder.error(f"Analysis stopped: {detail}. Please try again.")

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

    st.markdown(
        f'<div class="video-title"><h1>{esc(r["title"])}</h1>'
        f'<span class="video-meta">{len(segments)} transcript segments · {len(visuals)} on-screen notes</span></div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([5, 6], gap="large")

    # ── Player column ───────────────────────────────────────────────────────────
    with left:
        st.markdown('<div class="sticky-anchor"></div>', unsafe_allow_html=True)

        seek = int(st.session_state.video_seek or 0)

        if video_path and (os.path.exists(str(video_path)) or str(video_path).startswith("http")):
            show_player(video_path, seek)
            if st.session_state.video_seek is not None:
                st.markdown(
                    H(f'<div class="now-playing"><span class="pulse-dot"></span>'
                      f'<span>Selected timestamp <b>{fmt_ts(seek)}</b></span></div>'),
                    unsafe_allow_html=True
                )
            else:
                st.markdown('<div class="seek-hint">Select a timestamp to jump to that moment.</div>', unsafe_allow_html=True)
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
            for label, body in briefing_sections(r):
                section_head(label)
                with st.container(border=True):
                    st.markdown(body)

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
                for idx, prompt in enumerate(suggested_questions(r["title"], segments, visuals)):
                    st.button(
                        prompt,
                        key=f"suggest_video_{idx}",
                        on_click=lambda q=prompt: st.session_state.__setitem__("_pending_video_q", q),
                        use_container_width=True,
                    )

            with st.form("video_ask_form", clear_on_submit=True):
                user_input = st.text_input(
                    "Your question",
                    placeholder="Ask about a moment in this video…",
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
                    timestamp_row(f"seg_{i}", seg.get("start"), str(seg["text"]).strip())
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
            with st.container(key="timeline", gap=None):
                for i, item in enumerate(visuals):
                    ts = item.get("timestamp") if isinstance(item, dict) else None
                    timestamp_row(f"vis_{i}", ts, describe_visual(item))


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
