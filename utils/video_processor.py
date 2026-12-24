import os
import shutil
import subprocess
import hashlib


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

    probe = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            video_path
        ],
        capture_output=True,
        text=True
    )

    if probe.returncode != 0:
        raise RuntimeError("Could not determine video duration.")

    duration = float(probe.stdout.strip())

    effective_interval = max(
        interval,
        int(duration / max_frames) + 1
    )

    video_id = hashlib.md5(
        os.path.abspath(video_path).encode()
    ).hexdigest()[:12]

    output_dir = os.path.join(FRAME_DIR, video_id)

    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    os.makedirs(output_dir, exist_ok=True)

    output_pattern = os.path.join(output_dir, "frame_%04d.jpg")

    command = [
        "ffmpeg",
        "-i", video_path,
        "-vf", f"fps=1/{effective_interval}:start_time=0:round=up",
        "-q:v", "2",
        "-y",
        output_pattern
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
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
        "-i", video_path,
        "-filter:v", f"select='gt(scene,{threshold})',showinfo",
        "-f", "null",
        "-"
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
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

    video_id = hashlib.md5(
        os.path.abspath(video_path).encode()
    ).hexdigest()[:12]

    output_dir = os.path.join(FRAME_DIR, f"{video_id}_scenes")

    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    os.makedirs(output_dir, exist_ok=True)

    frames = []

    for index, timestamp in enumerate(timestamps):

        output_path = os.path.join(
            output_dir,
            f"scene_{index:04d}.jpg"
        )

        command = [
            "ffmpeg",
            "-ss", str(timestamp),
            "-i", video_path,
            "-frames:v", "1",
            "-q:v", "2",
            "-y",
            output_path
        ]

        result = subprocess.run(
            command,
            capture_output=True,
            text=True
        )

        if result.returncode != 0 or not os.path.isfile(output_path):
            continue

        frames.append({
            "path": output_path,
            "timestamp": timestamp
        })

    return frames
