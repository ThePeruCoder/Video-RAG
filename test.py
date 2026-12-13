
import os
import subprocess
import tempfile

import utils.video_processor as vp


def create_test_video(path):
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
        vp.extract_scene_frames("missing_video.mp4")
        raise AssertionError("Missing video was accepted")
    except FileNotFoundError:
        pass

    print("PASS: Missing video handling")


def test_scene_frame_extraction():
    with tempfile.TemporaryDirectory() as temp_dir:
        video_path = os.path.join(temp_dir, "scene.mp4")
        vp.FRAME_DIR = os.path.join(temp_dir, "frames")

        create_test_video(video_path)

        frames = vp.extract_scene_frames(video_path, threshold=0.3)

        assert len(frames) >= 1
        assert all(os.path.isfile(frame["path"]) for frame in frames)

        timestamps = [frame["timestamp"] for frame in frames]

        assert any(1.5 <= t <= 2.5 for t in timestamps), timestamps

    print("PASS: Scene frame extraction and timestamps")


def test_scene_frame_cleanup():
    with tempfile.TemporaryDirectory() as temp_dir:
        video_path = os.path.join(temp_dir, "scene.mp4")
        vp.FRAME_DIR = os.path.join(temp_dir, "frames")

        create_test_video(video_path)

        frames = vp.extract_scene_frames(video_path)

        output_dir = os.path.dirname(frames[0]["path"])

        stale_file = os.path.join(output_dir, "stale.jpg")

        with open(stale_file, "w") as file:
            file.write("stale")

        vp.extract_scene_frames(video_path)

        assert not os.path.exists(stale_file)

    print("PASS: Scene frame cleanup")


if __name__ == "__main__":
    test_missing_video()
    test_scene_frame_extraction()
    test_scene_frame_cleanup()

    print("\nALL TESTS PASSED!")
