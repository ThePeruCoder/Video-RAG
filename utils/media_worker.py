"""One download per subprocess. Connection restrictions apply only to this worker."""

import ipaddress
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit

from utils import media


def check_url(url):
    parsed = urlsplit(url)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname
            or parsed.username is not None or parsed.port not in (None, 80, 443)):
        raise ValueError("Provide a public HTTP or HTTPS media URL.")
    if parsed.hostname.rstrip(".").lower() == "localhost":
        raise ValueError("Only public media destinations are allowed.")
    try:
        address = ipaddress.ip_address(parsed.hostname)
    except ValueError:
        return  # DNS answers are checked at connect time.
    check_address(address)


def check_address(address):
    address = getattr(address, "ipv4_mapped", None) or address
    if not address.is_global or address.is_multicast or address.is_reserved:
        raise ValueError("Only public media destinations are allowed.")


def guard(event, args):
    if event == "socket.connect":
        # Check the actual numeric endpoint, including redirects and CDN fragments.
        destination = args[1]
        if not isinstance(destination, tuple) or destination[1] not in (80, 443):
            raise PermissionError("Unsupported media destination.")
        check_address(ipaddress.ip_address(destination[0]))
    elif event == "subprocess.Popen":
        raise PermissionError("External downloaders are disabled.")


def platform_files(url, folder, audio_only):
    import yt_dlp
    from yt_dlp.networking._urllib import UrllibRH

    class NativeDownloader(yt_dlp.YoutubeDL):
        def build_request_director(self, handlers, preferences=None):
            # Use the Python socket transport for every request, including redirects.
            return super().build_request_director([UrllibRH])

    def progress(status):
        if status.get("downloaded_bytes", 0) > media.MAX_BYTES or sum(
            f.stat().st_size for f in folder.iterdir() if f.is_file()
        ) > media.MAX_BYTES:
            raise ValueError("Media exceeds the 256 MiB size limit.")

    options = {
        "format": "bestaudio/best" if audio_only else
                  "bestvideo[height<=720][vcodec^=avc1]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "noplaylist": True, "playlistend": 1, "quiet": True, "no_warnings": True,
        "socket_timeout": 30, "max_filesize": media.MAX_BYTES, "proxy": "",
        "progress_hooks": [progress], "external_downloader": {"default": "native"},
        "ffmpeg_location": str(folder / "disabled"), "cachedir": False,
    }
    with NativeDownloader(options) as ydl:
        info = ydl.extract_info(url, download=False)
        if not info or info.get("_type", "video") != "video" or info.get("is_live"):
            raise ValueError("Provide a single recorded video.")
        if (info.get("duration") or 0) > media.MAX_SECONDS:
            raise ValueError("Media exceeds the two-hour duration limit.")
        tracks = info.get("requested_formats") or [info]
        if len(tracks) > 2:
            raise ValueError("Unsupported media tracks.")
        files = []
        for i, track in enumerate(tracks):
            check_url(track["url"])
            ext = track.get("ext", "mp4")
            if not ext.isalnum():
                raise ValueError("Unsupported media extension.")
            path = folder / f"track{i}.{ext}"
            ok, _ = ydl.dl(str(path), track)
            if not ok or not path.is_file():
                raise ValueError("Media download failed or exceeded the size limit.")
            files.append(path.name)
        return files


if __name__ == "__main__":
    from utils.audio_processor import download_direct_media

    url, directory, mode = json.load(sys.stdin)
    folder = Path(directory)
    check_url(url)
    # Do not let implicit proxy routing bypass the destination check.
    for key in list(os.environ):
        if key.lower().endswith("_proxy"):
            del os.environ[key]
    os.environ["NETRC"] = os.devnull
    sys.addaudithook(guard)
    if mode == "direct":
        files = [Path(download_direct_media(url, directory=directory)).name]
    else:
        files = platform_files(url, folder, mode == "audio")
    (folder / "files.json").write_text(json.dumps(files))
