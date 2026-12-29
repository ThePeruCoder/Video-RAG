from dotenv import load_dotenv

from core.rag import ask_question
from core.video_pipeline import release_playback, run_pipeline


load_dotenv()


if __name__ == "__main__":
    source = input(
        "Enter video URL or local media file path: "
    ).strip()

    try:
        result = run_pipeline(source, lambda step, state: print(f"{step} - {state}"))

    except (ValueError, FileNotFoundError, RuntimeError) as e:
        print(f"\nError: {e}")
        raise SystemExit(1)

    except Exception as e:
        print(f"\nPipeline failed: {e}")
        raise SystemExit(1)

    release_playback(result)  # The CLI uses the indexed content only.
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
