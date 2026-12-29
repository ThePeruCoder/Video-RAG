from pathlib import Path

import streamlit as st

_STATIC_CSS = Path(__file__).with_name("styles.css").read_text(encoding="utf-8")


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


_theme_paths = {
    "System": "M2 3H22V17H2ZM12 17V21M8 21H16",
    "Light": "M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l2 2m10 10 2 2M5 19l2-2M17 7l2-2",
    "Dark": "M21 13A9 9 0 1 1 11 3a7 7 0 0 0 10 10Z",
}
THEMES = tuple(_theme_paths)


def icon_mask(path):
    return (
        "url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' "
        "viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.8' "
        "stroke-linecap='round' stroke-linejoin='round'%3E"
        f"%3Cpath d='{path}'/%3E%3C/svg%3E\")"
    )


def apply_theme():
    theme = st.session_state.get("ui_theme", "System")
    _root_vars = palette_css(DARK if theme == "Dark" else LIGHT)
    if theme == "System":
        _root_vars += "@media (prefers-color-scheme: dark) {" + palette_css(DARK) + "}"
    _root_vars += ":root{" + "".join(
        f"--icon-{name}:{icon_mask(path)};" for name, path in _theme_paths.items()
    ) + f"--theme-icon:var(--icon-{theme});--check:{icon_mask('M4 12L9 17L20 6')};}}"
    st.markdown(f"<style>{_root_vars}{_STATIC_CSS}</style>", unsafe_allow_html=True)
