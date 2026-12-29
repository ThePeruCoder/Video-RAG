"""Video analysis shared by the CLI and Streamlit."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.neon_vector_store import index_video
from core.rag import load_rag_chain
from core.summarizer import generate_title, summarize
from core.transcriber import transcribe_all
from core.vision_analyzer import describe_frames
from core.youtube_analyzer import analyze_youtube
from utils.audio_processor import process_video_input
from utils.media import media_job
from utils.video_processor import extract_frames
from utils.youtube import youtube_url


def run_pipeline(source: str, update_step=None, *, allow_local=True) -> dict:
    source = source.strip()
    url = youtube_url(source)
    if url:
        return _analyze(source, url, update_step)
    if not allow_local and not source.startswith(("http://", "https://")):
        raise ValueError("Enter a public video URL. Local paths are disabled.")

    with media_job() as folder:
        result = _analyze(source, None, update_step)
        path = Path(result["video_path"])
        if path.is_relative_to(folder):
            # Retain only the player file until the result is replaced or discarded.
            playback = TemporaryDirectory(prefix="video-player-")
            try:
                result["video_path"] = str(path.replace(Path(playback.name) / path.name))
            except BaseException:
                playback.cleanup()
                raise
            result["_playback"] = playback
        return result


def release_playback(result):
    if result and (playback := result.pop("_playback", None)):
        playback.cleanup()


def _analyze(source, url, update_step):
    @contextmanager
    def stage(key):
        if update_step:
            update_step(key, "active")
        yield
        if update_step:
            update_step(key, "done")

    if url:
        with stage("youtube"):
            video_path = url
            transcription = analyze_youtube(url)
            visuals = transcription["visual_descriptions"]
    else:
        with stage("audio"):
            video_data = process_video_input(source)
            video_path = video_data["video_path"]
        with stage("transcript"):
            transcription = transcribe_all(video_data["chunks"])

    transcript = transcription["text"]
    segments = transcription["segments"]
    # For silent YouTube videos, brief the visuals without inventing speech.
    briefing = transcript
    if url and not segments:
        briefing = "\n".join(item["description"] for item in visuals)

    with stage("title"):
        title = generate_title(briefing)
    with stage("summary"):
        summary = summarize(briefing)
    with stage("extract"):
        action_items = extract_action_items(briefing)
        decisions = extract_key_decisions(briefing)
        questions = extract_questions(briefing)

    if not url:
        with stage("visual"):
            visuals = describe_frames(extract_frames(video_path))

    with stage("rag"):
        video_id = url or source
        visual_count = index_video(video_id, transcript, segments, visuals)
        rag_chain = load_rag_chain(video_id)

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
        "transcript_segments": segments,
        "visual_descriptions": visuals,
        "visual_count": visual_count,
        "video_path": video_path,
    }
