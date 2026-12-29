import os
import re
import time

import streamlit as st

from core.rag import ask_question
from core.video_pipeline import release_playback, run_pipeline
from ui.chat import render_video_chat, seek_to
from ui.components import H, esc, section_head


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


def analyse_video(source, allow_local, intro, status):
    if not source.strip():
        st.error("Please enter a video URL or file path." if allow_local else "Please enter a video URL.")
        return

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


def _conversation(r, segments, visuals):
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


def _transcript(r, segments):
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


def render_video(r):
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
            _conversation(r, segments, visuals)

        with tab_transcript:
            _transcript(r, segments)

        # On screen
        with tab_visual:
            if not visuals:
                st.caption("No on-screen descriptions were generated for this video.")
            with st.container(key="timeline", gap=None):
                for i, item in enumerate(visuals):
                    ts = item.get("timestamp") if isinstance(item, dict) else None
                    timestamp_row(f"vis_{i}", ts, describe_visual(item))
