
from dotenv import load_dotenv

from utils.audio_processor import process_video_input
from utils.video_processor import extract_frames

from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import (
    extract_action_items,
    extract_key_decisions,
    extract_questions
)
from core.vision_analyzer import describe_frames
from core.neon_vector_store import index_visual_descriptions
from core.rag import build_rag_chain, ask_question


load_dotenv()


def run_pipeline(source: str) -> dict:
    print("Starting AI Video Assistant")

    # 1. Download/reuse video and extract audio
    video_data = process_video_input(source)

    chunks = video_data["chunks"]
    video_path = video_data["video_path"]

    # 2. Transcription
    print("\nTranscribing audio...")
    transcription = transcribe_all(chunks)

    transcript = transcription["text"]

    print(
        f"Raw transcription (first 300 characters): "
        f"{transcript[:300]}"
    )

    # 3. Text analysis
    print("\nGenerating title...")
    title = generate_title(transcript)

    print("\nGenerating summary...")
    summary = summarize(transcript)

    print("\nExtracting action items...")
    action_items = extract_action_items(transcript)

    print("\nExtracting key decisions...")
    decisions = extract_key_decisions(transcript)

    print("\nExtracting open questions...")
    questions = extract_questions(transcript)

    # 4. Visual analysis
    print("\nExtracting video frames...")
    frames = extract_frames(video_path)

    print(f"Extracted {len(frames)} frames.")

    print("\nAnalyzing video frames...")
    visual_descriptions = describe_frames(frames)

    print(
        f"Generated {len(visual_descriptions)} "
        f"visual descriptions."
    )

    # 5. Index transcript in Neon
    print("\nIndexing transcript into Neon...")

    rag_chain = build_rag_chain(
        transcript,
        transcription["segments"],
        video_id=source
    )

    # 6. Index visual descriptions in Neon
    print("\nIndexing visual descriptions into Neon...")

    visual_count = index_visual_descriptions(
        source,
        visual_descriptions
    )

    print(f"Indexed {visual_count} visual descriptions.")

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
        "transcript_segments": transcription["segments"],
        "visual_descriptions": visual_descriptions,
        "video_path": video_path
    }


if __name__ == "__main__":
    source = input(
        "Enter video URL or local media file path: "
    ).strip()

    try:
        result = run_pipeline(source)

    except (ValueError, FileNotFoundError, RuntimeError) as e:
        print(f"\nError: {e}")
        raise SystemExit(1)

    except Exception as e:
        print(f"\nPipeline failed: {e}")
        raise SystemExit(1)

    print("\n" + "=" * 60)
    print(f"📌 Title: {result['title']}")
    print(f"\n📋 Summary:\n{result['summary']}")
    print(f"\n✅ Action Items:\n{result['action_items']}")
    print(f"\n🔑 Key Decisions:\n{result['key_decisions']}")
    print(f"\n❓ Open Questions:\n{result['open_questions']}")
    print("=" * 60)

    print("\n💬 Chat with your video (type 'exit' to quit)\n")

    rag_chain = result["rag_chain"]

    while True:
        question = input("You: ").strip()

        if question.lower() in ["exit", "quit", "q"]:
            print("👋 Goodbye!")
            break

        if not question:
            continue

        try:
            answer = ask_question(rag_chain, question)
            print(f"\n🤖 Assistant: {answer}\n")

        except Exception as e:
            print(f"\nError answering question: {e}\n")
