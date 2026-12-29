import html

import streamlit as st


def esc(value) -> str:
    return html.escape(str(value if value is not None else ""))


def H(markup: str) -> str:
    """Collapse indented HTML so Markdown never treats it as a code block."""
    return "".join(line.strip() for line in markup.strip().splitlines())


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
