<h1 align="center"><img src="assets/banner.png" alt="Video &amp; Document Search — Find the moment. Trace the source." width="100%"></h1>

<p align="center">
  <a href="https://video-rag-crzcnv6dmrreetxda3vrcz.streamlit.app/"><img alt="Live demo" src="https://img.shields.io/badge/demo-live-brightgreen"></a>
  <img alt="Python 3.13+" src="https://img.shields.io/badge/python-3.13%2B-blue">
  <img alt="Streamlit" src="https://img.shields.io/badge/UI-Streamlit-ff4b4b">
</p>

<p align="center">
  <a href="#using-the-app">Using the app</a> ·
  <a href="#self-hosting">Self-hosting</a> ·
  <a href="#streamlit-community-cloud">Streamlit Cloud</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#limitations">Limitations</a> ·
  <a href="#troubleshooting">Troubleshooting</a>
</p>

Ask a question about a video or document. Video answers link to timestamps in the player. Document answers cite a page or slide.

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

## Using the app

Video and Document have separate conversations. Use **Change source** to switch files or links. The theme menu in the upper right offers System, Light and Dark.

### Video

Paste a public YouTube link or a direct link to an MP4, WebM or MOV file and select **Analyse video**. Videos outside YouTube need both audio and video tracks.

Streamlit accepts public video URLs by default. To use local paths, [run the app locally](#local-setup) and enable local file access. The CLI accepts local paths without extra configuration.

Try [IBM Technology’s video on vector databases](https://www.youtube.com/watch?v=rXFV1ivDe6c) and ask “When does the speaker explain semantic search?”

| Tab | What it shows |
| --- | --- |
| **Briefing** | Summary, action items, decisions and open questions. Use **Download briefing (.md)** to save a copy. |
| **Conversation** | Answers with clickable timestamps. |
| **Transcript** | Searchable speech segments and the full transcript. |
| **On screen** | Visual descriptions by timestamp. |

### Document

Upload a PDF, DOCX, PPTX, TXT or Markdown file up to **20 MB** and select **Analyse document**. PDF and PowerPoint citations preserve page and slide numbers. DOCX, TXT and Markdown citations always show page 1.

**Data retention** — Clearing a conversation leaves indexed video and document content in Neon.

## Self-hosting

You’ll need API keys from [Groq](https://groq.com) and [Voyage AI](https://www.voyageai.com), plus a [Neon](https://neon.tech) PostgreSQL connection string. Video analysis also requires a [Gemini API key](https://ai.google.dev). The app [creates the database tables](#database-tables) on first use.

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

For a trusted local Streamlit instance, add `VIDEO_RAG_ALLOW_LOCAL_FILES=1` to `.env` to enable server-local paths. Leave this unset on shared or hosted instances.

Run the app from the project root.

```bash
uv run streamlit run app.py
```

Streamlit prints the local URL to open (by default `http://localhost:8501`).

### Streamlit Community Cloud

Set the entry point to `app.py`. Add the four values from [Local setup](#local-setup) under **App settings → Secrets** as top-level entries. [packages.txt](packages.txt) installs FFmpeg for non-YouTube media.

### Command line

Run the video pipeline without Streamlit. It prints the briefing and starts a question loop. Type `exit`, `quit` or `q` to stop.

```bash
uv run python main.py
```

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
            A1["FFmpeg / Python wave<br/>16 kHz mono, 8-min chunks"]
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

<details>
<summary><b>Video pipeline</b></summary>

- **YouTube** — [Gemini](https://aistudio.google.com/docs/video-understanding#youtube) analyses the [canonical URL](utils/youtube.py) directly. One request returns timestamped speech and visual descriptions.
- **Other videos** — [The media processor](utils/audio_processor.py) reads local files, downloads direct links or uses yt-dlp for other URLs. [Whisper](core/transcriber.py) transcribes eight-minute audio chunks. [FFmpeg](utils/video_processor.py) samples up to 20 frames for [Gemini](core/vision_analyzer.py) to describe. If all sampled frames fail, analysis stops before replacing the existing index.

Groq writes the briefing from the transcript or, for silent YouTube videos, the visual descriptions. For inputs over 32,000 UTF-8 bytes, the [extractor](core/extractor.py) processes action items, decisions and open questions in chunks, then merges each list in order and removes exact duplicates.

The [indexer](core/neon_vector_store.py) groups speech into roughly 500-character chunks and stores each distinct visual description once per timestamp.

</details>

<details>
<summary><b>Document pipeline</b></summary>

The [parser](utils/document_processor.py) extracts text by page, slide or heading. In DOCX files, it reads paragraphs and tables in document order so each table row inherits the nearest preceding heading and its level. The [chunker](utils/document_chunker.py) splits each section into parent passages of up to 3,000 characters and searchable excerpts of up to 1,000. Each excerpt links to its parent so the answer includes context around the match.

</details>

<details>
<summary><b>Search and answers</b></summary>

[Hybrid search](core/neon_vector_store.py) retrieves up to 10 matches each from pgvector and PostgreSQL full-text search. Reciprocal rank fusion combines the lists, then FlashRank reranks the matches. [Groq](core/rag.py) receives up to four passages to answer the question. The app checks timestamp citations and document name–page pairs against those passages and marks mismatches as `[unverified citation]`.

| | Video | Document |
| --- | --- | --- |
| Search query | Original question | Groq rewrites the question, falling back to the original if rewriting fails |
| Answer context | Transcript or visual chunks with timestamps | Parent passages with page or slide numbers |

</details>

<details>
<summary><b>Models</b></summary>

| Task | Default model |
| --- | --- |
| YouTube analysis | Gemini `gemini-3.6-flash` |
| Other video transcription | Groq `whisper-large-v3-turbo` |
| Frame descriptions | Gemini `gemini-3.5-flash-lite` |
| Briefings and answers | Groq `openai/gpt-oss-120b` |
| Embeddings | Voyage AI `voyage-4` |
| Reranking | FlashRank `ms-marco-MiniLM-L-12-v2` |

</details>

## Database tables

On first connection, the app checks for pgvector and the three tables below. If anything is missing, it runs [`core/schema.sql`](core/schema.sql). Creation privileges are needed only for missing objects. Existing tables and data stay intact.

| Table | Contents |
| --- | --- |
| `video_chunks` | Timestamped speech and visual descriptions |
| `document_parent_chunks` | Longer passages used to answer questions |
| `document_chunks` | Searchable excerpts linked to their parent passages |

Both searchable tables store Voyage embeddings and generate the English full-text search column from each chunk’s content.

### Re-indexing

The app identifies documents by the SHA-256 hash of their contents. Uploading the same file again replaces its rows.

Videos use the canonical YouTube URL or the supplied media URL or path. Once embeddings are ready, a single transaction replaces both speech and visuals. If indexing fails, the previous data stays intact. A successful visual-only analysis clears any earlier transcript.

To remove duplicates from older versions, analyse each affected video once.

## Project structure

```text
.
├── app.py              # Streamlit application
├── main.py             # CLI entry point
├── core/               # Video analysis, embeddings and RAG
│   └── schema.sql      # Automatic database setup
├── utils/              # Media and document processing
├── tests/              # Regression tests
├── assets/             # Banner and UI screenshots
├── pyproject.toml      # Project dependencies
├── requirements.txt    # Deployment dependencies
└── packages.txt        # System dependencies
```

## Troubleshooting

| Issue | What to do |
| --- | --- |
| Missing credentials | Check `.env` locally or **App settings → Secrets** on Streamlit Cloud. |
| Database setup denied | Use a role that can enable pgvector and create tables. |
| Unreachable analysis service | Check DNS on the Streamlit host for Neon and the API providers. |
| Gemini 403 | Check API key permissions and model access. |
| Gemini 429 | Check rate limits and remaining quota. |
| Gemini 503 | Wait and retry. See [Gemini troubleshooting](https://aistudio.google.com/docs/troubleshooting). |
| Gemini output limit | Try a shorter video. |
| YouTube player unavailable | Check whether the owner allows embedding. |
| Video download failed | Try a direct MP4 link or a local file. |
| No extractable text | Run OCR on scanned pages before uploading. |
| Voyage rate limit | Indexing retries after 30 and 60 seconds. If both retries fail, check your quota. |

## Limitations

- YouTube videos must be public. Owners can disable embedded playback.
- Non-YouTube media is limited to 256 MiB and two hours. Remote downloads require public HTTP or HTTPS endpoints on ports 80 or 443. Downloads and individual FFmpeg operations each have a five-minute timeout. Duration probes have a 30-second timeout.
- Processing files are temporary. Streamlit keeps a downloaded video for playback until the result is replaced or released. The CLI discards it after analysis. These limits and cleanup rules do not change Neon retention.
- Long videos may exceed Gemini’s limits. Visual sampling can miss brief events.
- Whisper transcription and keyword search are configured for English.
- Document uploads are limited to **20 MB**. Scanned pages require OCR before upload.
- Each search uses one source and the current question. Answers draw on up to four passages.
- API quotas and service outages can interrupt analysis.
