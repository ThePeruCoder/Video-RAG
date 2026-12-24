<h1 align="center"><img src="assets/banner.png" alt="Video &amp; Document Search — Find the moment. Trace the source." width="100%"></h1>

<p align="center">
  <a href="https://video-rag-crzcnv6dmrreetxda3vrcz.streamlit.app/"><img alt="Live demo" src="https://img.shields.io/badge/demo-live-brightgreen"></a>
  <img alt="Python 3.13+" src="https://img.shields.io/badge/python-3.13%2B-blue">
  <img alt="Streamlit" src="https://img.shields.io/badge/UI-Streamlit-ff4b4b">
</p>

<p align="center">
  <a href="https://video-rag-crzcnv6dmrreetxda3vrcz.streamlit.app/"><b>Live demo</b></a> ·
  <a href="#using-the-app">Using the app</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#streamlit-community-cloud">Streamlit Cloud</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#under-the-hood">Under the hood</a> ·
  <a href="#limitations">Limitations</a> ·
  <a href="#troubleshooting">Troubleshooting</a>
</p>

Ask questions about a video or document and follow each answer back to a **timestamp**, **page** or **slide**. For public YouTube videos, Gemini reads the URL directly. Click a timestamp to jump to that moment in the embedded YouTube player.

<p align="center">
  <sub>Built with Groq · Google Gemini · Voyage AI · Neon + pgvector · FlashRank</sub>
</p>

<table align="center">
  <tr>
    <td width="50%" align="center">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="assets/video-dark.png">
        <img src="assets/video-light.png" alt="Video workspace with a URL or file path field and Analyse video button">
      </picture>
      <br><sub><b>Video workspace</b></sub>
    </td>
    <td width="50%" align="center">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="assets/document-dark.png">
        <img src="assets/document-light.png" alt="Document workspace with a 20 MB uploader and Analyse document button">
      </picture>
      <br><sub><b>Document workspace</b></sub>
    </td>
  </tr>
</table>

<p align="center">
  <sub>The screenshots follow your device’s colour preference. In the app, use the icon in the upper-right corner to choose System (default), Light or Dark.</sub>
</p>

## What you can do

- **Explore a video.** Search spoken content, review visual notes, and jump to the moments cited in answers.
- **Download a briefing.** Save the title and summary as Markdown. The app includes action items, key decisions and open questions when it finds them.
- **Ask about a document.** Upload one PDF, DOCX, PPTX, TXT or Markdown file up to **20 MB**. Use page or slide references to check answers against the original.
- **Switch workspaces.** Video and Document keep separate results and conversations in the current Streamlit session. Use **Change source** to analyse another item.

### Supported video sources

| Source | How the app processes it | Playback |
| --- | --- | --- |
| Public YouTube video | Gemini analyses speech and visuals together from the URL | Embedded YouTube player |
| Direct MP4 link | The app downloads the file, transcribes speech with Groq Whisper and describes FFmpeg frames with Gemini | Downloaded file |
| Local video | The app runs the same Whisper and frame analysis on a file accessible to the server | Local file |

YouTube analysis skips yt-dlp, Deno, Whisper and FFmpeg. This avoids the media download request that could return HTTP 403 on Streamlit Cloud. For other URLs, the app checks the path before the query string. It downloads files ending in `.mp4`, `.webm`, `.mov`, `.mp3`, `.wav` or `.m4a` directly. Other URLs, including extensionless media links, go through yt-dlp.

## How it works

```mermaid
flowchart LR
    A["Video or document"] --> B["Extract text<br/>transcript, visual descriptions,<br/>or document text"]
    B --> C["Chunk and embed<br/>Voyage AI"]
    C --> D[("Neon + pgvector")]
    Q["Your question"] --> E["Hybrid search<br/>vector + keyword, merged with RRF"]
    D --> E
    E --> F["Rerank<br/>FlashRank"]
    F --> G["Answer with citations<br/>Groq"]

    classDef input fill:#e0f2fe,color:#0c4a6e,stroke:#0284c7
    classDef storage fill:#dcfce7,color:#14532d,stroke:#16a34a
    classDef retrieval fill:#fef3c7,color:#78350f,stroke:#d97706
    classDef generation fill:#ede9fe,color:#4c1d95,stroke:#8b5cf6

    class A,B,C,Q input
    class D storage
    class E,F retrieval
    class G generation
```

In short: the source is turned into text chunks that are embedded and stored. A question runs a vector search and a keyword search, the results are merged and reranked, and only the top few chunks go to the LLM, which answers from them and cites them.

<details>
<summary><b>Full architecture diagram</b> (both pipelines)</summary>

```mermaid
flowchart TB
    UI["Streamlit Interface"]

    subgraph VIDEO["Video RAG"]
        direction TB
        VI["Video URL or Local File"]

        subgraph AUDIO["Audio Processing"]
            direction LR
            A1["FFmpeg / pydub<br/>16 kHz mono, 8-min chunks"]
            A2["Groq Whisper"]
            A1 --> A2
        end

        A3["Transcript Chunking"]
        A2 --> A3

        subgraph VISUAL["Visual Processing"]
            direction LR
            V1["FFmpeg Frame Extraction"]
            V2["Gemini Vision"]
            V1 --> V2
        end

        VB["Groq Briefing<br/>title, summary, action items,<br/>decisions, open questions"]
        VE["Voyage AI Embeddings"]
        VS[("Neon: video_chunks")]
        VR["Hybrid Retrieval + RRF"]
        VF["FlashRank Reranking"]
        VA["Groq Answer Generation"]

        VI -->|Public YouTube URL| YT["Gemini video understanding"]
        YT -->|Speech| A3
        YT --> VB
        YT -->|Visual descriptions| VE
        VI -->|Other media| A1
        VI -->|Other media| V1
        A2 --> VB
        A3 --> VE
        V2 --> VE
        VE --> VS --> VR --> VF --> VA
    end

    subgraph DOCUMENT["Document RAG"]
        direction TB
        DI["PDF / DOCX / PPTX / TXT / MD"]
        DE["Document Text Extraction"]
        DC["Parent-Child Chunking"]

        DVE["Voyage AI Embeddings"]
        DCS[("Neon: document_chunks")]
        DPS[("Neon: document_parent_chunks")]

        DR["Query Rewriting + Hybrid Retrieval"]
        DF["FlashRank Reranking"]
        DP["Parent Context Retrieval"]
        DA["Groq Answer Generation"]

        DI --> DE --> DC
        DC -->|"Child chunks"| DVE --> DCS
        DC -->|"Parent chunks"| DPS
        DCS --> DR --> DF --> DP
        DPS --> DP
        DP --> DA
    end

    UI --> VI
    UI --> DI
    VB --> UI
    VA --> UI
    DA --> UI

    classDef interface fill:#334155,color:#fff,stroke:#64748b
    classDef processing fill:#e0f2fe,color:#0c4a6e,stroke:#0284c7
    classDef storage fill:#dcfce7,color:#14532d,stroke:#16a34a
    classDef retrieval fill:#fef3c7,color:#78350f,stroke:#d97706
    classDef generation fill:#ede9fe,color:#4c1d95,stroke:#8b5cf6

    class UI interface
    class VI,YT,A1,A2,A3,V1,V2,VE,DI,DE,DC,DVE processing
    class VS,DCS,DPS storage
    class VR,VF,DR,DF,DP retrieval
    class VB,VA,DA generation
```

</details>

## Quick start

For the full app, get API keys for [Groq](https://groq.com), [Google Gemini](https://ai.google.dev) and [Voyage AI](https://www.voyageai.com). Create a [Neon](https://neon.tech) PostgreSQL database and copy its connection string into `DATABASE_URL`. The app [sets up pgvector and the tables automatically](#database-tables) on first use.

Document RAG uses Groq, Voyage AI and Neon. Video analysis also uses Gemini. Each provider’s quotas and pricing apply.

### Local setup

Install Python 3.13+ and [uv](https://docs.astral.sh/uv/). For local files and other non-YouTube media, also install FFmpeg and ffprobe and make them available on your `PATH`.

```bash
git clone https://github.com/ThePeruCoder/Video-RAG.git
cd Video-RAG
uv sync
```

Create a `.env` file in the project root and replace the placeholders. Keep credentials out of Git.

```dotenv
GROQ_API_KEY="your-groq-key"
GEMINI_API_KEY="your-gemini-key"
VOYAGE_API_KEY="your-voyage-key"
DATABASE_URL="your-neon-connection-string"
```

Run the app from the project root.

```bash
uv run streamlit run app.py
```

Streamlit prints the local URL to open (by default `http://localhost:8501`).

### Streamlit Community Cloud

Use `app.py` as the entry point. In **App settings → Secrets**, paste the four quoted assignments from [Local setup](#local-setup) with your actual values at the top level. Keep [packages.txt](packages.txt) in the repository so FFmpeg is available for other media.

**Already configured all four secrets?** YouTube analysis uses your existing `GEMINI_API_KEY`. You can leave `GEMINI_VIDEO_MODEL` unset. You don't need a YouTube API key, cookies or Deno.

### Optional model settings

These overrides work in either `.env` or Streamlit Secrets.

| Variable | Default | Applies to |
| --- | --- | --- |
| `GEMINI_VIDEO_MODEL` | `gemini-3.6-flash` | YouTube speech and visual analysis |
| `GROQ_STT_MODEL` | `whisper-large-v3-turbo` | Speech transcription for other media |

### Using the app

#### Video

1. Select **Video**, enter a public YouTube link, a direct MP4 URL or a file path on the Streamlit host, then select **Analyse video**. The progress bar shows the current stage and how many stages have finished.
2. The results view puts the player beside four tabs. Use **Download briefing (.md)** under the player to save the briefing.
3. Select a timestamp to seek. The highlighted row and **Selected timestamp** show the last position you chose. Press **Play** if your browser pauses the video.

| Tab | What to try |
| --- | --- |
| **Briefing** | Read the summary and any action items, decisions or open questions. |
| **Conversation** | Choose a suggested question or enter your own. Use the timestamp buttons below an answer to check the source. |
| **Transcript** | Search for a phrase, browse matching segments in groups of 20 or expand **Plain transcript**. |
| **On screen** | Browse the visual timeline and select a time to see what the model described. |

For example, try [IBM Technology’s video on vector databases](https://www.youtube.com/watch?v=rXFV1ivDe6c) and ask “When does the speaker explain semantic search?”

#### Document

Select **Document**, choose **Upload**, then select **Analyse document**. The results show the extracted page or slide count and the number of indexed chunks alongside **Conversation**. Check the citation under an answer against the original file.

#### Command line

Run the video pipeline without Streamlit. It prints the briefing and starts a question loop. Type `exit`, `quit` or `q` to stop.

```bash
uv run python main.py
```

## Under the hood

<details>
<summary><b>Video pipeline</b>, step by step</summary>

1. [The shared pipeline](core/video_pipeline.py) routes public YouTube links to [Gemini video understanding](https://aistudio.google.com/docs/video-understanding#youtube). [The adapter](core/youtube_analyzer.py) sends the canonical URL and asks for speech segments and visual descriptions in one request. Times are in seconds. The server downloads no YouTube media. The app recognises watch, `youtu.be`, Shorts, embed and `/live/` links.
2. For other sources, [the media processor](utils/audio_processor.py) uses a local file, downloads direct media or uses yt-dlp for other platforms. It converts audio to 16 kHz mono WAV and creates eight-minute chunks. [Groq Whisper](core/transcriber.py) transcribes the chunks in English.
3. Groq generates the title, summary, action items, key decisions and open questions. Silent YouTube videos use visual descriptions for the briefing.
4. For non-YouTube media, [FFmpeg](utils/video_processor.py) samples up to 20 frames at intervals of at least 30 seconds. [Gemini](core/vision_analyzer.py) describes each frame.
5. [The indexer](core/neon_vector_store.py) groups transcript segments into chunks of about 500 characters, carrying the last segment into the next chunk for context. It stores each distinct visual description at a given timestamp once. The same description at different timestamps stays searchable at each moment.
6. **Ask** ([`core/rag.py`](core/rag.py)): hybrid retrieval, reranking, then a Groq answer with `[MM:SS]` citations.

</details>

<details>
<summary><b>Document pipeline</b>, step by step</summary>

1. **Extract** ([`utils/document_processor.py`](utils/document_processor.py)): PDFs are read page by page and PPTX slide by slide (the slide title becomes the section). DOCX, TXT and Markdown count as one page, with heading styles (DOCX) or `#` headings (Markdown) as sections. DOCX tables are flattened into `cell | cell` rows.
2. **Chunk** ([`utils/document_chunker.py`](utils/document_chunker.py)): parent chunks contain up to 3,000 characters and child chunks up to 1,000. Adjacent chunks can share up to 300 characters for parents and 200 for children. Actual overlap depends on sentence boundaries and can be zero. Chunks stay within a section.
3. **Index** ([`core/neon_vector_store.py`](core/neon_vector_store.py)): child chunks are embedded and stored in `document_chunks` with a link to their parent. Parents go to `document_parent_chunks`.
4. **Ask** ([`core/rag.py`](core/rag.py)): query rewriting, hybrid retrieval, reranking, parent lookup, then a Groq answer.

</details>

<details>
<summary><b>Retrieval and answering</b>, video vs. document</summary>

| | Video | Document |
| --- | --- | --- |
| Vector search | pgvector cosine distance, 10 candidates | Same |
| Keyword search | PostgreSQL full-text (`websearch_to_tsquery`, English), 10 candidates | Same |
| Fusion | Reciprocal Rank Fusion, constant 60 | Same |
| Reranking | FlashRank `ms-marco-MiniLM-L-12-v2`, keep up to 4 | FlashRank over the fused children, then up to 4 unique parents |
| Query rewriting | No | Groq rewrites the question into a standalone query (falls back to the original if that fails) |
| Context sent to the LLM | Up to 4 chunks, labelled transcript or visual description, with timestamps | Up to 4 parent chunks, labelled with document and page or slide |
| If unsupported | "I could not find this information in the video." | "I could not find this information in the document." |

Both answer prompts tell the model to use only the retrieved context. The video prompt also forbids inventing or calculating timestamps.

</details>

<details>
<summary><b>Design notes</b></summary>

- **Source IDs.** YouTube videos use their canonical watch URL. Other videos use the supplied URL or path. A document is identified by the SHA-256 of its file contents.
- **Re-indexing.** Re-analysing a document replaces its rows. For videos, the app [replaces speech and visuals together](#video-re-indexing).
- **Parent-child chunks.** Small child chunks are what gets searched, which keeps matches precise. The larger parent chunk is what the LLM reads, which keeps the surrounding context.
- **One table for spoken and on-screen content.** Transcript and frame-description chunks share `video_chunks`, told apart by `source_type`, so a single query can retrieve either.

</details>

<details>
<summary><b>Models, settings and libraries</b></summary>

| Component | Setting |
| --- | --- |
| Language and UI | Python 3.13, Streamlit, LangChain (for the Groq calls and prompts) |
| Public YouTube videos | Gemini `gemini-3.6-flash` for speech and visuals, Streamlit YouTube embed for playback |
| Other media | requests, yt-dlp, FFmpeg, pydub |
| Other media transcription | Groq `whisper-large-v3-turbo`, English, segment timestamps, `temperature=0`. Each audio chunk can be at most 24,000,000 bytes |
| Text generation | Groq `openai/gpt-oss-120b`, `temperature=0.3` for answers, summary and title, `0.2` for the extraction steps |
| Sampled frames | Gemini `gemini-3.5-flash-lite`, `temperature=0.2`, `max_output_tokens=400` |
| Embeddings | Voyage AI `voyage-4`, batches of 16 |
| Vector store | Neon PostgreSQL with pgvector, plus PostgreSQL full-text search |
| Document parsing | PyMuPDF, python-docx, python-pptx |
| Packaging | uv |

For YouTube, the prompt asks Gemini for up to 20 visual descriptions. The app accepts the returned list without enforcing that limit. For other videos, FFmpeg samples up to 20 frames, increasing the interval beyond 30 seconds for longer videos.

</details>

## Database tables

On the first database connection, the app checks for pgvector and all three tables. If anything is missing, it runs [`core/schema.sql`](core/schema.sql). Use a Neon role that can enable the `vector` extension and create tables for initial setup. Existing tables and their data are preserved. Setup does not migrate incompatible schemas.

| Table | Contents |
| --- | --- |
| `video_chunks` | Timestamped speech and visual descriptions |
| `document_parent_chunks` | Longer passages used to answer questions |
| `document_chunks` | Searchable excerpts linked to their parent passages |

Both searchable tables store Voyage embeddings and generate the English full-text search column from each chunk’s content.

### Video re-indexing

The app prepares the new embeddings before replacing a video’s transcript and visual chunks in one transaction. If embedding or the database write fails, the previous index stays intact. A successful analysis with only visuals removes any earlier transcript for that video.

**To clear duplicates from older versions**, analyse each affected video once. The app leaves other videos untouched.

We verified this in Chrome against Neon using [Me at the zoo](https://www.youtube.com/watch?v=jNQXAC9IVRw). The video started with 15 visual rows. The first successful run replaced them with five, and the second replaced all five again, confirmed by new row IDs. Both runs stored one transcript chunk. Gemini’s output can vary, so the number of notes may differ between runs.

## Project structure

```text
.
├── app.py                    # Streamlit app (video and document modes)
├── main.py                   # command-line video pipeline
├── assets/
│   ├── banner.png            # README banner
│   ├── document-dark.png     # document workspace previews
│   ├── document-light.png
│   ├── video-dark.png        # video workspace previews
│   └── video-light.png
├── core/
│   ├── video_pipeline.py     # shared Streamlit and CLI video workflow
│   ├── youtube_analyzer.py   # Gemini URL analysis and timestamp validation
│   ├── transcriber.py        # Groq Whisper transcription
│   ├── summarizer.py         # title and summary
│   ├── extractor.py          # action items, decisions, open questions
│   ├── vision_analyzer.py    # Gemini frame descriptions
│   ├── embeddings.py         # Voyage AI embeddings with rate-limit retries
│   ├── schema.sql            # pgvector, chunk tables and full-text search columns
│   ├── neon_vector_store.py  # schema setup, atomic video re-indexing and hybrid search
│   └── rag.py                # prompts, answer chains, query rewriting
├── utils/
│   ├── audio_processor.py    # download, WAV conversion, audio chunking
│   ├── youtube.py            # YouTube URL normalization
│   ├── video_processor.py    # frame extraction
│   ├── document_processor.py # PDF, DOCX, PPTX, TXT, MD extraction
│   └── document_chunker.py   # parent-child chunking
├── .gitignore                # local secrets, generated files and test.py
├── .python-version           # Python version for local development
├── packages.txt              # FFmpeg for Streamlit Community Cloud
├── pyproject.toml            # project metadata and Python dependencies
├── README.md                 # setup, usage and architecture
├── requirements.txt          # pip dependencies for deployment
└── uv.lock                   # locked dependency versions for uv
```

**Local files.** Git ignores `.env`, the local unit test file `test.py` and the `downloads/`, `frames/` and `logs/` directories. If you have `test.py` locally, run it with `uv run python test.py`.

## Troubleshooting

### Gemini YouTube analysis failed (503)

Gemini was temporarily unavailable, often because of high demand. The app displays the same checklist about visibility, model access, keys and quota for every Gemini API error. **A 503 alone doesn't mean your secrets are wrong.**

Wait a little and select **Analyse video** again. If it keeps happening, allow more time between attempts or set `GEMINI_VIDEO_MODEL` to another model available to your project that supports YouTube URLs and structured output. The app does not switch models automatically. See [Google’s Gemini API troubleshooting guide](https://aistudio.google.com/docs/troubleshooting).

<details>
<summary>Other errors and playback issues</summary>

| Message or behaviour | Meaning |
| --- | --- |
| Missing API key or database URL | Check the project’s `.env` locally or the app’s top-level Secrets on Streamlit Cloud. |
| `Database setup needs permission to enable pgvector and create tables` | Use the Neon database owner or another role with the required permissions for the first connection. |
| `The server could not reach an analysis service` | The app could not resolve a service hostname. Retry the analysis. If it persists, check DNS connectivity from the machine running Streamlit to Neon and the API providers. |
| `Gemini YouTube analysis failed (429)` | Check your Gemini rate limits and remaining quota before retrying. |
| `Gemini YouTube analysis failed (403)` | Check the Gemini key’s permissions and model access. This response comes from Gemini. The app never downloads the YouTube media. |
| `Gemini reached its output limit` | Try a shorter public video. The app rejects truncated results before indexing. |
| Analysis succeeds but the YouTube player is unavailable | Check whether the owner allows embedding. A public video can still restrict playback on other sites. |
| `Video download failed: ...` | For other hosted platforms, yt-dlp could not fetch the URL. Try a direct MP4 link or a local file. |
| `Unsupported document format: ...` | Only `.pdf`, `.docx`, `.pptx`, `.txt` and `.md` are accepted. |
| `No extractable text found in document.` | The file has no text layer. Scanned PDFs are not OCR-processed. |
| `Voyage rate limit reached. Retrying in Ns...` | During video or document indexing, the app retries a rate-limited batch after 30 seconds, then after 60 seconds (three attempts total). The app has no retry loop for individual query embeddings. |
| "I could not find this information in the video" (or document) | The retrieved chunks did not support an answer. The model is told not to guess. |

</details>

## Limitations

### Video sources and playback

- **YouTube access.** Use a public video or a completed public livestream recording. Private and unlisted videos are unsupported. Shared start times are ignored, so the full video is analysed. Long videos can exceed the model’s input or output limits.
- **Playback.** An owner can disable embedding even when analysis succeeds. The selected timestamp stays fixed at the last jump while playback continues.
- **Local files.** A path must exist on the machine running Streamlit. A cloud deployment cannot read a path on your laptop.
- **Accuracy and coverage.** Speech, timestamps and visual notes can contain errors. YouTube analysis requests up to 20 visual descriptions. Other videos use at most 20 sampled frames, at least 30 seconds apart. Brief events can be missed. Gemini is prompted to preserve the spoken language. Whisper and keyword search are configured for English.

### Documents and answers

- **Upload size.** The document workspace accepts one file up to **20 MB**. Split larger documents before uploading. Each analysis covers a single source.
- **Text extraction.** There is no OCR. Image-only pages and slides can be skipped, so the extracted count may be lower than the original. PDF and PPTX citations keep the original page or slide numbers. DOCX, TXT and Markdown are treated as one page.
- **Follow-up questions.** The conversation displays earlier messages, but each search uses the current question. Repeat the subject in follow-ups. The answer model receives up to four retrieved passages, so it can miss relevant details. Check important claims against the source. The project has no published quality benchmark.

### Services and storage

- **Availability.** Both workflows require internet access, hosted APIs and a working Neon connection. Quotas and temporary outages can interrupt analysis. See [troubleshooting](#troubleshooting).
- **Indexing time.** The embedding client waits 21 seconds between batches of 16 chunks. The progress bar counts completed stages, so a long indexing stage can leave it unchanged for a while.
- **Data retention.** Clearing a conversation leaves indexed content in Neon.
