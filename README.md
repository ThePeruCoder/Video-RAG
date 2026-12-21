<p align="center">
  <img src="assets/banner.png" alt="VideoRAG: watch less, understand more. Every answer cites its source." width="100%">
</p>

<p align="center">
  <a href="https://video-rag-crzcnv6dmrreetxda3vrcz.streamlit.app/"><img alt="Live demo" src="https://img.shields.io/badge/demo-live-brightgreen"></a>
  <img alt="Python 3.13+" src="https://img.shields.io/badge/python-3.13%2B-blue">
  <img alt="Streamlit" src="https://img.shields.io/badge/UI-Streamlit-ff4b4b">
</p>

<p align="center">
  <a href="https://video-rag-crzcnv6dmrreetxda3vrcz.streamlit.app/"><b>Live demo</b></a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#under-the-hood">Under the hood</a> ·
  <a href="#troubleshooting">Troubleshooting</a>
</p>

Ask questions about a video or a document and get answers that point back to where they came from: a **timestamp** for video, a **page or slide** for documents. Everything is retrieved from your own source first, and the model is told to say so when the answer isn't there.

<p align="center">
  <sub>Built with Groq · Google Gemini · Voyage AI · Neon + pgvector · FlashRank</sub>
</p>

<table align="center">
  <tr>
    <td width="50%" align="center">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="assets/video-dark.png">
        <img src="assets/video-light.png" alt="The Video workspace: add a source, analyse, ask and jump">
      </picture>
      <br><sub><b>Video workspace</b></sub>
    </td>
    <td width="50%" align="center">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="assets/document-dark.png">
        <img src="assets/document-light.png" alt="The Document workspace: upload, analyse, ask and verify">
      </picture>
      <br><sub><b>Document workspace</b></sub>
    </td>
  </tr>
</table>

<p align="center">
  <sub>Landing screens, in the app's light and dark themes (toggle in the sidebar). Screens after an analysis, such as the briefing and chat, aren't pictured.</sub>
</p>

## What you can do

-  **Ask a video.** Questions draw on the transcript and on descriptions of sampled frames, so you can ask about what is said and what is shown. Click a timestamp in an answer and the player jumps there.
-  **Get a briefing.** Each video gets a title, summary, action items, key decisions and open questions, which you can download as Markdown.
-  **Ask a document.** Upload a PDF, DOCX, PPTX, TXT or Markdown file. Answers cite the document and the page or slide.
-  **Hybrid retrieval.** Vector search and keyword search are merged with Reciprocal Rank Fusion, then reranked with FlashRank.
-  **Parent-child chunks for documents.** Small chunks are searched for precision, and the larger chunk around the match is what the model reads.
-  **No guessing.** If the retrieved text doesn't support an answer, the model is instructed to say it couldn't find the information.

**Before you run it yourself:** it depends on four hosted services (Groq, Gemini, Voyage AI and a Neon database), you create the database tables yourself, and video transcription is English only. See [Limitations](#limitations).

## How it works

```mermaid
flowchart LR
    A["Video or document"] --> B["Extract text<br/>transcript, frame descriptions,<br/>or document text"]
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
            A3["Transcript Chunking"]
            A1 --> A2 --> A3
        end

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

        VI --> A1
        VI --> V1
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
    class VI,A1,A2,A3,V1,V2,VE,DI,DE,DC,DVE processing
    class VS,DCS,DPS storage
    class VR,VF,DR,DF,DP retrieval
    class VB,VA,DA generation
```

</details>

## Quick start

**You need:** Python 3.13+ and [uv](https://docs.astral.sh/uv/), FFmpeg and ffprobe on your `PATH`, API keys for [Groq](https://groq.com), [Google Gemini](https://ai.google.dev) and [Voyage AI](https://www.voyageai.com), and a [Neon](https://neon.tech) PostgreSQL database with the `pgvector` extension and the [tables below](#database-tables).

All four are hosted services, so usage is subject to each provider's quotas and pricing. The embedding client already retries when Voyage AI rate-limits it.

```bash
git clone https://github.com/ThePeruCoder/Video-RAG.git
cd Video-RAG
uv sync
```

Create a `.env` file in the project root (it is listed in `.gitignore`):

```dotenv
GROQ_API_KEY=       # transcription, answers, briefing, query rewriting
GEMINI_API_KEY=     # frame descriptions (video mode only)
VOYAGE_API_KEY=     # embeddings
DATABASE_URL=       # Neon PostgreSQL connection
```

An optional `GROQ_STT_MODEL` overrides the transcription model. Then start the app:

```bash
uv run streamlit run app.py
```

Streamlit prints the local URL to open (by default `http://localhost:8501`).

### Using the app

- **Video mode:** paste a video URL or a local file path and select **Analyse video**. Results open in four tabs: *Briefing*, *Conversation*, *Transcript* (searchable, 20 segments per page) and *On screen* (the frame descriptions). Clicking a `[MM:SS]` timestamp seeks the player. If the video file is no longer on disk, playback is disabled but timestamps still show.
- **Document mode:** upload a file, select **Analyse document**, and ask away. Answers cite `[Document: name, Page/Slide: N]`.
- **Command line:** the video pipeline also runs without the UI. It prints the briefing and then starts a question loop (type `exit`, `quit` or `q` to stop).

  ```bash
  uv run python main.py
  ```

## Under the hood

<details>
<summary><b>Video pipeline</b>, step by step</summary>

1. **Ingest** ([`utils/audio_processor.py`](utils/audio_processor.py)): a URL is downloaded with yt-dlp, or a local file path is used. Audio is converted to 16 kHz mono WAV and split into 8-minute chunks.
2. **Transcribe** ([`core/transcriber.py`](core/transcriber.py)): each chunk goes to Groq Whisper in English. Segment timestamps are offset by the chunk's start time.
3. **Brief** ([`core/summarizer.py`](core/summarizer.py), [`core/extractor.py`](core/extractor.py)): Groq generates a title, summary, action items, key decisions and open questions from the transcript.
4. **Sample frames** ([`utils/video_processor.py`](utils/video_processor.py)): FFmpeg takes a frame every 30 seconds, with the interval widened for long videos to stay within 20 frames.
5. **Describe frames** ([`core/vision_analyzer.py`](core/vision_analyzer.py)): Gemini writes a 120 to 180 word description of each frame. A frame that fails is skipped with a warning.
6. **Index** ([`core/neon_vector_store.py`](core/neon_vector_store.py)): transcript segments are grouped into chunks of about 500 characters, with the last segment repeated at the start of the next. Each frame description becomes its own chunk. All chunks are embedded and stored in `video_chunks`, tagged `transcript` or `visual`.
7. **Ask** ([`core/rag.py`](core/rag.py)): hybrid retrieval, reranking, then a Groq answer with `[MM:SS]` citations.

</details>

<details>
<summary><b>Document pipeline</b>, step by step</summary>

1. **Extract** ([`utils/document_processor.py`](utils/document_processor.py)): PDFs are read page by page and PPTX slide by slide (the slide title becomes the section). DOCX, TXT and Markdown count as one page, with heading styles (DOCX) or `#` headings (Markdown) as sections. DOCX tables are flattened into `cell | cell` rows.
2. **Chunk** ([`utils/document_chunker.py`](utils/document_chunker.py)): text is split on sentence boundaries into parent chunks (up to 3,000 characters, 300 overlap) and, within each parent, child chunks (up to 1,000 characters, 200 overlap). Chunks never cross a section boundary.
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
| Reranking | FlashRank `ms-marco-MiniLM-L-12-v2`, keep top 4 | FlashRank over the fused children, then up to 4 unique parents |
| Query rewriting | No | Groq rewrites the question into a standalone query (falls back to the original if that fails) |
| Context sent to the LLM | The 4 chunks, labelled transcript or visual description, with timestamps | The 4 parent chunks, labelled with document and page or slide |
| If unsupported | "I could not find this information in the video." | "I could not find this information in the document." |

Both answer prompts tell the model to use only the retrieved context. The video prompt also forbids inventing or calculating timestamps.

</details>

<details>
<summary><b>Design notes</b></summary>

- **Source IDs.** A video is identified by the URL or path you entered. A document is identified by the SHA-256 of its file contents.
- **Re-indexing.** Re-analysing a document replaces its rows. Re-analysing a video replaces its transcript chunks but adds its visual chunks again.
- **Parent-child chunks.** Small child chunks are what gets searched, which keeps matches precise. The larger parent chunk is what the LLM reads, which keeps the surrounding context.
- **One table for spoken and on-screen content.** Transcript and frame-description chunks share `video_chunks`, told apart by `source_type`, so a single query can retrieve either.

</details>

<details>
<summary><b>Models, settings and libraries</b></summary>

| Component | Setting |
| --- | --- |
| Language and UI | Python 3.13, Streamlit, LangChain (for the Groq calls and prompts) |
| Media | yt-dlp, FFmpeg, pydub |
| Transcription | Groq `whisper-large-v3-turbo`, English, segment timestamps, `temperature=0`. Each audio chunk must be under 24,000,000 bytes |
| Text generation | Groq `openai/gpt-oss-120b`, `temperature=0.3` for answers, summary and title, `0.2` for the extraction steps |
| Vision | Gemini `gemini-3.5-flash-lite`, `temperature=0.2`, `max_output_tokens=400` |
| Embeddings | Voyage AI `voyage-4`, batches of 16 |
| Vector store | Neon PostgreSQL with pgvector, plus PostgreSQL full-text search |
| Document parsing | PyMuPDF, python-docx, python-pptx |
| Packaging | uv |

The frame sampling values (every 30 s, at most 20 frames) are the code's defaults, and the app doesn't expose them.

</details>

## Database tables

The code never creates tables, so they must exist before you index anything. These are the columns it reads and writes, taken from its queries:

```text
video_chunks            id, video_id, chunk_index, content, embedding,
                        start_seconds, end_seconds, source_type, content_tsv

document_chunks         id, document_id, document_name, chunk_index, content, embedding,
                        page_number, section, heading_level, parent_id, content_tsv

document_parent_chunks  id, document_id, document_name, parent_index, content,
                        page_number, section, heading_level
```

- `embedding` is a pgvector column, and its dimension has to match the output of `voyage-4`.
- `content_tsv` is a `tsvector` used by the full-text queries. The code's `INSERT` statements don't write it, so the database has to fill it from `content`.

## Project structure

```
.
├── app.py                    # Streamlit app (video and document modes)
├── main.py                   # command-line video pipeline
├── core/
│   ├── transcriber.py        # Groq Whisper transcription
│   ├── summarizer.py         # title and summary
│   ├── extractor.py          # action items, decisions, open questions
│   ├── vision_analyzer.py    # Gemini frame descriptions
│   ├── embeddings.py         # Voyage AI embeddings with rate-limit retries
│   ├── neon_vector_store.py  # indexing, hybrid search, RRF, reranking
│   └── rag.py                # prompts, answer chains, query rewriting
├── utils/
│   ├── audio_processor.py    # download, WAV conversion, audio chunking
│   ├── video_processor.py    # frame extraction
│   ├── document_processor.py # PDF, DOCX, PPTX, TXT, MD extraction
│   └── document_chunker.py   # parent-child chunking
├── pyproject.toml            # dependencies
├── uv.lock
├── packages.txt              # system package (ffmpeg) for the hosted app
└── .python-version
```

## Troubleshooting

<details>
<summary>Error messages and what they mean</summary>

| Message or behaviour | Meaning |
| --- | --- |
| `GROQ_API_KEY is missing from .env`, `GEMINI_API_KEY is missing.`, `VOYAGE_API_KEY missing from .env`, `DATABASE_URL missing from .env` | The variable is not set. Check the `.env` file in the project root. |
| `Video download failed: ...` | yt-dlp could not fetch the URL. Try a public video or a local file. |
| `Unsupported document format: ...` | Only `.pdf`, `.docx`, `.pptx`, `.txt` and `.md` are accepted. |
| `No extractable text found in document.` | The file has no text layer. Scanned PDFs are not OCR-processed. |
| `Voyage rate limit reached. Retrying in Ns...` | Not an error. The embedding client waits and retries up to three times. |
| "I could not find this information in the video" (or document) | The retrieved chunks did not support an answer. The model is told not to guess. |

</details>

## Limitations

- **Hosted services only.** Processing needs Groq, Gemini, Voyage AI and Neon. There is no offline mode.
- **Manual database setup.** The tables must be created yourself.
- **English only.** Transcription is fixed to English.
- **Slow indexing.** The embedding client waits 21 seconds between batches of 16 chunks, so large inputs take a while to index.
- **Visual coverage.** Frames are sampled at fixed intervals, up to 20 per video, so short on-screen events can be missed. Descriptions come from a vision model and can be wrong.
- **Scanned documents.** There is no OCR.
- **Page citations.** DOCX, TXT and Markdown files count as a single page. PDF pages and PPTX slides keep their own numbers.
- **URL sources.** URLs must be downloadable by yt-dlp. The code passes no cookies or credentials, so videos that require a login will fail.
- **Duplicate visual chunks.** Re-analysing the same video adds its visual-description chunks again, so they can accumulate.
- **No tests or evaluation.** The repository has no automated tests and nothing that measures retrieval or answer quality, so none is claimed.
