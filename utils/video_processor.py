import os
import tempfile
import subprocess
from utils import media


FRAME_DIR = "frames"



def extract_frames(
    video_path: str,
    interval: int = 30,
    max_frames: int = 20
) -> list[dict]:

    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if interval <= 0:
        raise ValueError("Frame interval must be greater than zero.")

    if max_frames <= 0:
        raise ValueError("Maximum frames must be greater than zero.")

    duration = media.duration(video_path)

    effective_interval = max(
        interval,
        int(duration / max_frames) + 1
    )

    root = media.work_dir.get() or FRAME_DIR
    os.makedirs(root, exist_ok=True)
    output_dir = tempfile.mkdtemp(prefix="frames-", dir=root)

    output_pattern = os.path.join(output_dir, "frame_%04d.jpg")

    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-max_pixels", "16777216",
        *media.INPUT_OPTIONS, "-i", os.path.abspath(video_path),
        "-vf", f"fps=1/{effective_interval}:start_time=0:round=up",
        "-frames:v", str(max_frames),
        "-q:v", "2",
        "-y",
        output_pattern
    ]

    result = subprocess.run(
        command, stderr=subprocess.DEVNULL, timeout=media.PROCESS_TIMEOUT
    )

    if result.returncode != 0:
        raise RuntimeError("Frame extraction failed.")

    frames = []

    for index, filename in enumerate(sorted(os.listdir(output_dir))):
        if filename.endswith(".jpg"):
            frames.append({
                "path": os.path.join(output_dir, filename),
                "timestamp": index * effective_interval
            })

    if not frames:
        raise RuntimeError("No frames were extracted.")

    return frames


def detect_scenes(video_path: str, threshold: float = 0.3) -> list[float]:

    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if not 0 < threshold <= 1:
        raise ValueError("Scene threshold must be between 0 and 1.")

    command = [
        "ffmpeg",
        *media.INPUT_OPTIONS, "-i", os.path.abspath(video_path),
        "-filter:v", f"select='gt(scene,{threshold})',showinfo",
        "-f", "null",
        "-"
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        timeout=media.PROCESS_TIMEOUT, text=True
    )

    if result.returncode != 0:
        raise RuntimeError("Scene detection failed.")

    timestamps = []

    for line in result.stderr.splitlines():
        if "pts_time:" in line:
            try:
                timestamp = float(line.split("pts_time:")[1].split()[0])
                timestamps.append(timestamp)
            except (ValueError, IndexError):
                continue

    return timestamps


def extract_scene_frames(
    video_path: str,
    threshold: float = 0.3
) -> list[dict]:

    timestamps = detect_scenes(video_path, threshold)

    if not timestamps:
        return []

    root = media.work_dir.get() or FRAME_DIR
    os.makedirs(root, exist_ok=True)
    output_dir = tempfile.mkdtemp(prefix="scenes-", dir=root)

    frames = []

    for index, timestamp in enumerate(timestamps):

        output_path = os.path.join(
            output_dir,
            f"scene_{index:04d}.jpg"
        )

        command = [
            "ffmpeg",
            "-ss", str(timestamp),
            *media.INPUT_OPTIONS, "-i", os.path.abspath(video_path),
            "-frames:v", "1",
            "-q:v", "2",
            "-y",
            output_path
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            timeout=media.PROCESS_TIMEOUT, text=True
        )

        if result.returncode != 0 or not os.path.isfile(output_path):
            continue

        frames.append({
            "path": output_path,
            "timestamp": timestamp
        })

    return frames
