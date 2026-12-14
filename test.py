
from unittest.mock import patch

from core.vision_analyzer import describe_frames


def test_all_frames_succeed():
    frames = [
        {"path": "frame1.jpg", "timestamp": 0},
        {"path": "frame2.jpg", "timestamp": 30},
    ]

    results = [
        {"timestamp": 0, "description": "A person speaking."},
        {"timestamp": 30, "description": "A diagram on screen."},
    ]

    with patch(
        "core.vision_analyzer.describe_frame",
        side_effect=results
    ):
        descriptions = describe_frames(frames)

    assert descriptions == results
    assert len(descriptions) == 2

    print("PASS: All frames analyzed successfully")


def test_failed_frame_is_skipped():
    frames = [
        {"path": "frame1.jpg", "timestamp": 0},
        {"path": "frame2.jpg", "timestamp": 30},
        {"path": "frame3.jpg", "timestamp": 60},
    ]

    def mock_describe(image_path, timestamp):
        if timestamp == 30:
            raise Exception("429 RESOURCE_EXHAUSTED")

        return {
            "timestamp": timestamp,
            "description": f"Description at {timestamp}s"
        }

    with patch(
        "core.vision_analyzer.describe_frame",
        side_effect=mock_describe
    ):
        descriptions = describe_frames(frames)

    assert len(descriptions) == 2
    assert descriptions[0]["timestamp"] == 0
    assert descriptions[1]["timestamp"] == 60

    print("PASS: Failed frame skipped and remaining frames processed")


def test_all_frames_fail():
    frames = [
        {"path": "frame1.jpg", "timestamp": 0},
        {"path": "frame2.jpg", "timestamp": 30},
    ]

    with patch(
        "core.vision_analyzer.describe_frame",
        side_effect=Exception("API unavailable")
    ):
        descriptions = describe_frames(frames)

    assert descriptions == []

    print("PASS: Handles all frames failing")


def test_fatal_errors_propagate():
    frames = [
        {"path": "missing.jpg", "timestamp": 0},
    ]

    with patch(
        "core.vision_analyzer.describe_frame",
        side_effect=FileNotFoundError("Frame not found")
    ):
        try:
            describe_frames(frames)
            assert False, "Expected FileNotFoundError"
        except FileNotFoundError:
            pass

    print("PASS: Fatal input errors propagate")


if __name__ == "__main__":
    test_all_frames_succeed()
    test_failed_frame_is_skipped()
    test_all_frames_fail()
    test_fatal_errors_propagate()

    print("\nALL TESTS PASSED!")
