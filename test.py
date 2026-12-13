
import os
import subprocess
import tempfile

import utils.video_processor as vp


def create_test_video(path):
    # 2 seconds red, followed by 2 seconds blue.
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel", "error",
            "-f", "lavfi",
            "-i", "color=c=red:s=160x120:r=10:d=2",
            "-f", "lavfi",
            "-i", "color=c=blue:s=160x120:r=10:d=2",
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0",
            "-pix_fmt", "yuv420p",
            "-y",
            path,
        ],
        check=True,
    )


def test_missing_video():
    try:
        vp.detect_scenes("missing_video.mp4")
        raise AssertionError("Missing video was accepted")
    except FileNotFoundError:
        pass

    print("PASS: Missing video handling")


def test_invalid_threshold():
    with tempfile.NamedTemporaryFile(suffix=".mp4") as video:
        for threshold in [0, -0.1, 1.1]:
            try:
                vp.detect_scenes(video.name, threshold)
                raise AssertionError("Invalid threshold was accepted")
            except ValueError:
                pass

    print("PASS: Invalid threshold handling")


def test_scene_detection():
    with tempfile.TemporaryDirectory() as temp_dir:
        video_path = os.path.join(temp_dir, "scene.mp4")
        create_test_video(video_path)

        timestamps = vp.detect_scenes(video_path, threshold=0.3)

        assert len(timestamps) >= 1, "No scene transition detected"
        assert any(1.5 <= timestamp <= 2.5 for timestamp in timestamps), (
            f"Expected transition near 2 seconds, got {timestamps}"
        )

    print("PASS: Scene transition detection")


if __name__ == "__main__":
    test_missing_video()
    test_invalid_threshold()
    test_scene_detection()

    print("\nALL TESTS PASSED!")
