from dotenv import load_dotenv
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag import build_rag_chain, ask_question


load_dotenv()

def run_pipeline(source :str) -> dict:
    print("starting AI Video Assistant")

    chunks = process_input(source)

    transcription = transcribe_all(chunks)
    transcript = transcription["text"]
    print(f"raw transcription (first 300 characters ) {transcript[:300]}")

    title = generate_title(transcript)

    summary = summarize(transcript)

    action_item = extract_action_items(transcript)

    decisions = extract_key_decisions(transcript)
    questions = extract_questions(transcript)
    
    rag_chain = build_rag_chain(
        transcript,
        transcription["segments"],
        video_id=source
    )

    return {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        "action_items": action_item,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
        "transcript_segments": transcription["segments"],
    }

if __name__ == "__main__":
    source = input("Enter video URL or local media file path: ").strip()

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