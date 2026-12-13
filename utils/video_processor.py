import os
import shutil
import subprocess
import hashlib


FRAME_DIR = "frames"


def extract_frames(video_path: str, interval: int = 10) -> list[dict]:

    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if interval <= 0:
        raise ValueError("Frame interval must be greater than zero.")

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
        "-vf", f"fps=1/{interval}",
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
                "timestamp": index * interval
            })

    if not frames:
        raise RuntimeError("No frames were extracted.")

    return frames