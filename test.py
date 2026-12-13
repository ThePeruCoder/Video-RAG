
import runpy
import sys
from unittest.mock import MagicMock, patch


class MockSessionState(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError:
            raise AttributeError(key)

    def __setattr__(self, key, value):
        self[key] = value


def test_streamlit_multimodal_pipeline():
    source = "https://example.com/test-video"

    video_data = {
        "video_path": "downloads/test_video.mp4",
        "chunks": ["audio_chunk"]
    }

    transcription = {
        "text": "Transformers use self-attention.",
        "segments": [
            {
                "text": "Transformers use self-attention.",
                "start": 0,
                "end": 5
            }
        ]
    }

    frames = [{"path": "frame.jpg", "timestamp": 0}]

    descriptions = [
        {
            "timestamp": 0,
            "description": "A Transformer encoder-decoder diagram."
        }
    ]

    call_order = []

    mock_st = MagicMock()
    mock_st.session_state = MockSessionState({
        "result": None,
        "chat_history": [],
        "processing": False,
        "pipeline_done": False,
        "pipeline_steps": {}
    })

    mock_st.text_input.side_effect = [source, ""]
    mock_st.button.side_effect = [True, False, False]

    def make_column():
        column = MagicMock()
        column.__enter__ = MagicMock(return_value=None)
        column.__exit__ = MagicMock(return_value=False)
        return column

    def mock_columns(spec, **kwargs):
        count = spec if isinstance(spec, int) else len(spec)
        return [make_column() for _ in range(count)]

    mock_st.columns.side_effect = mock_columns

    mock_st.expander.return_value.__enter__ = MagicMock(
        return_value=None
    )
    mock_st.expander.return_value.__exit__ = MagicMock(
        return_value=False
    )

    mock_st.rerun.side_effect = RuntimeError("RERUN")

    patches = [
        patch(
            "utils.audio_processor.process_video_input",
            return_value=video_data
        ),
        patch(
            "utils.video_processor.extract_frames",
            side_effect=lambda path: (
                call_order.append("frames") or frames
            )
        ),
        patch(
            "core.transcriber.transcribe_all",
            side_effect=lambda chunks: (
                call_order.append("transcription") or transcription
            )
        ),
        patch(
            "core.summarizer.generate_title",
            return_value="Transformer Introduction"
        ),
        patch(
            "core.summarizer.summarize",
            return_value="Introduction to Transformers."
        ),
        patch(
            "core.extractor.extract_action_items",
            return_value="None"
        ),
        patch(
            "core.extractor.extract_key_decisions",
            return_value="None"
        ),
        patch(
            "core.extractor.extract_questions",
            return_value="None"
        ),
        patch(
            "core.vision_analyzer.describe_frames",
            side_effect=lambda items: (
                call_order.append("vision") or descriptions
            )
        ),
        patch(
            "core.rag.build_rag_chain",
            side_effect=lambda *args, **kwargs: (
                call_order.append("transcript_index")
                or "mock_rag_chain"
            )
        ),
        patch(
            "core.neon_vector_store.index_visual_descriptions",
            side_effect=lambda *args, **kwargs: (
                call_order.append("visual_index") or 1
            )
        ),
    ]

    started_patches = []

    try:
        for item in patches:
            item.start()
            started_patches.append(item)

        with patch.dict(sys.modules, {"streamlit": mock_st}):
            try:
                runpy.run_path("app.py", run_name="__main__")
            except RuntimeError as error:
                if str(error) != "RERUN":
                    raise

        result = mock_st.session_state["result"]

        assert result["title"] == "Transformer Introduction"
        assert result["transcript"] == transcription["text"]
        assert result["video_path"] == video_data["video_path"]
        assert result["visual_descriptions"] == descriptions
        assert result["rag_chain"] == "mock_rag_chain"

        assert call_order == [
            "transcription",
            "frames",
            "vision",
            "transcript_index",
            "visual_index"
        ]

        assert mock_st.session_state["pipeline_steps"]["visual"] == "done"
        assert mock_st.session_state["pipeline_done"] is True

        print("PASS: Streamlit multimodal pipeline")
        print("PASS: Transcript and visual indexing order")
        print("PASS: Multimodal results in session state")
        print("PASS: Visual progress status")

    finally:
        for item in reversed(started_patches):
            item.stop()


if __name__ == "__main__":
    test_streamlit_multimodal_pipeline()
    print("\nALL TESTS PASSED!")
