
import os
import subprocess
import tempfile

import utils.video_processor as vp


def create_test_video(path, color):
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel", "error",
            "-f", "lavfi",
            "-i", f"color=c={color}:s=160x120:r=1",
            "-t", "3",
            "-pix_fmt", "yuv420p",
            "-y",
            path,
        ],
        check=True,
    )


def test_missing_video():
    try:
        vp.extract_frames("missing_video.mp4")
        raise AssertionError("Missing video was accepted")
    except FileNotFoundError:
        pass

    print("PASS: Missing video handling")


def test_invalid_interval():
    with tempfile.NamedTemporaryFile(suffix=".mp4") as video:
        try:
            vp.extract_frames(video.name, interval=0)
            raise AssertionError("Invalid interval was accepted")
        except ValueError:
            pass

    print("PASS: Invalid interval handling")


def test_frame_extraction():
    with tempfile.TemporaryDirectory() as temp_dir:
        video_path = os.path.join(temp_dir, "sample.mp4")
        vp.FRAME_DIR = os.path.join(temp_dir, "frames")

        create_test_video(video_path, "red")

        frames = vp.extract_frames(video_path, interval=1)

        assert len(frames) == 3
        assert [f["timestamp"] for f in frames] == [0, 1, 2]

        for frame in frames:
            assert os.path.isfile(frame["path"])

    print("PASS: Frame extraction and timestamps")


def test_video_isolation():
    with tempfile.TemporaryDirectory() as temp_dir:
        vp.FRAME_DIR = os.path.join(temp_dir, "frames")

        video_a = os.path.join(temp_dir, "video_a.mp4")
        video_b = os.path.join(temp_dir, "video_b.mp4")

        create_test_video(video_a, "red")
        create_test_video(video_b, "blue")

        frames_a = vp.extract_frames(video_a, interval=1)
        frames_b = vp.extract_frames(video_b, interval=1)

        assert frames_a[0]["path"] != frames_b[0]["path"]
        assert os.path.dirname(frames_a[0]["path"]) != os.path.dirname(
            frames_b[0]["path"]
        )

    print("PASS: Separate directories for different videos")


def test_stale_frame_cleanup():
    with tempfile.TemporaryDirectory() as temp_dir:
        vp.FRAME_DIR = os.path.join(temp_dir, "frames")
        video_path = os.path.join(temp_dir, "sample.mp4")

        create_test_video(video_path, "green")

        frames = vp.extract_frames(video_path, interval=1)
        output_dir = os.path.dirname(frames[0]["path"])

        stale_path = os.path.join(output_dir, "stale.jpg")
        with open(stale_path, "w") as file:
            file.write("stale")

        vp.extract_frames(video_path, interval=1)

        assert not os.path.exists(stale_path)

    print("PASS: Stale frame cleanup")


if __name__ == "__main__":
    test_missing_video()
    test_invalid_interval()
    test_frame_extraction()
    test_video_isolation()
    test_stale_frame_cleanup()

    print("\nALL TESTS PASSED!")
