"""Recognize individual YouTube videos and strip playlist and tracking parameters."""

import re
from urllib.parse import parse_qs, urlsplit


def youtube_url(source: str) -> str | None:
    source = source.strip()
    parsed = urlsplit(source if "://" in source else "//" + source)
    host = (parsed.hostname or "").lower().rstrip(".")
    short = host in {"youtu.be", "www.youtu.be"}
    if not short and not any(
        host == domain or host.endswith("." + domain)
        for domain in ("youtube.com", "youtube-nocookie.com")
    ):
        return None

    path = parsed.path.strip("/")
    if short:
        video_id = path
    elif path == "watch":
        video_id = parse_qs(parsed.query).get("v", [""])[0]
    elif path.partition("/")[0] in {"shorts", "embed", "live", "v"}:
        video_id = path.partition("/")[2]
    else:
        video_id = ""

    if parsed.scheme not in {"", "http", "https"} or not re.fullmatch(
        r"[A-Za-z0-9_-]{11}", video_id
    ):
        raise ValueError("Enter a link to a single public YouTube video.")
    return f"https://www.youtube.com/watch?v={video_id}"
