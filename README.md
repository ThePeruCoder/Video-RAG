# VideoRAG

A Streamlit-based multimodal AI knowledge assistant for asking questions about videos and documents. Answers are grounded in retrieved content and include source citations: timestamps for videos and page or slide numbers for documents.

**Live Demo:** [https://video-rag-crzcnv6dmrreetxda3vrcz.streamlit.app/](https://video-rag-crzcnv6dmrreetxda3vrcz.streamlit.app/)

## Overview

VideoRAG provides two independent RAG pipelines through a single Streamlit interface:

- **Video RAG:** Transcribes video audio, extracts frames, generates visual descriptions, and indexes both sources for question answering with timestamp citations.
- **Document RAG:** Extracts text from uploaded documents, uses parent-child chunking, and answers questions with document and page/slide citations.

Both pipelines maintain separate ingestion workflows, storage tables, retrieval chains, and chat histories. They share common embedding and reranking implementations and use shared external infrastructure where applicable.

## Features

### Video RAG

- Video ingestion through URLs using `yt-dlp` or local video files.
- Audio extraction using FFmpeg and pydub.
- Groq Whisper transcription with segment-level timestamps.
- Automatic title, summary, action items, key decisions, and open questions generation.
- Frame extraction at configurable intervals and visual descriptions using Gemini Vision.
- Joint retrieval over transcript and visual-description chunks.
- Hybrid search with Reciprocal Rank Fusion (RRF) and FlashRank reranking.
- Timestamp citations that can seek the embedded video player.
- Briefing export as Markdown.
- Command-line interface through `main.py`.

### Document RAG

- Supports PDF, DOCX, PPTX, TXT, and Markdown.
- Preserves page, slide, and heading metadata where available.
- Parent-child chunking: smaller child chunks are embedded and searched, while larger parent chunks provide context.
- LLM-based query rewriting.
- Hybrid retrieval with RRF and FlashRank reranking.
- Parent-context retrieval.
- Citations containing document names and page or slide numbers.

## Architecture

```mermaid
flowchart TB
    UI["Streamlit Interface"]

    subgraph VIDEO["Video RAG"]
        direction TB
        VI["Video URL or Local File"]

        subgraph AUDIO["Audio Processing"]
            direction LR
            A1["FFmpeg / pydub"]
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

        VE["Voyage AI Embeddings"]
        VS[("Neon: video_chunks")]
        VR["Hybrid Retrieval + RRF"]
        VF["FlashRank Reranking"]
        VA["Groq Answer Generation"]

        VI --> A1
        VI --> V1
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
    class VA,DA generation
```

## Technology Stack

| Area | Technology |
|---|---|
| Language | Python 3.13 |
| UI | Streamlit |
| Media processing | yt-dlp, FFmpeg, pydub |
| Speech-to-text | Groq Whisper (`whisper-large-v3-turbo`) |
| Text generation | Groq (`openai/gpt-oss-120b`) |
| Vision | Google Gemini (`gemini-3.5-flash-lite`) |
| Embeddings | Voyage AI (`voyage-4`) |
| Vector database | Neon PostgreSQL, pgvector |
| Keyword search | PostgreSQL Full-Text Search |
| Reranking | FlashRank (`ms-marco-MiniLM-L-12-v2`) |
| Document parsing | PyMuPDF, python-docx, python-pptx |
| Packaging | uv |

## Installation

### Prerequisites

- Python 3.13
- [uv](https://docs.astral.sh/uv/)
- FFmpeg and ffprobe available on `PATH`
- Groq, Google Gemini, and Voyage AI API keys
- Neon PostgreSQL database with pgvector enabled

### Setup

```bash
git clone https://github.com/ThePeruCoder/Video-RAG.git
cd Video-RAG
uv sync
```

## Configuration

Create a `.env` file in the project root:

```dotenv
GROQ_API_KEY=
GEMINI_API_KEY=
VOYAGE_API_KEY=
DATABASE_URL=
```

| Variable | Required | Purpose |
|---|---|---|
| `GROQ_API_KEY` | Yes | Transcription, generation, extraction, and query rewriting |
| `GEMINI_API_KEY` | Video RAG | Video frame descriptions |
| `VOYAGE_API_KEY` | Yes | Embedding generation |
| `DATABASE_URL` | Yes | Neon PostgreSQL connection |

The `.env` file is excluded through `.gitignore`.

### Database

The application expects the following tables to exist in Neon PostgreSQL:

| Table | Purpose |
|---|---|
| `video_chunks` | Transcript and visual-description chunks |
| `document_chunks` | Embedded document child chunks |
| `document_parent_chunks` | Larger parent chunks used for context retrieval |

The `content_tsv` columns support PostgreSQL full-text search. Database schema creation must be performed separately.

## Usage

### Streamlit Application

```bash
uv run streamlit run app.py
```

1. Select Video or Document mode from the sidebar.
2. In Video mode, provide a supported video URL or local video file and select **Analyse video**.
3. In Document mode, upload a supported document and select **Analyse document**.
4. Ask questions in the conversation interface.

Answers include source citations:

- Video: `[MM:SS]`
- Documents: `[Document: name, Page/Slide: N]`

### Command-Line Interface

The video pipeline also supports a command-line interface:

```bash
uv run python main.py
```

Enter a video URL or local file path when prompted. The application generates a briefing and starts an interactive question-answering loop.

### Source Identifiers

- Video chunks are associated with the input source URL or file path.
- Documents are identified using the SHA-256 hash of their uploaded file contents.

## Limitations

- **External services:** Processing requires hosted Groq, Gemini, Voyage AI, and Neon services. There is no offline mode.
- **Database setup:** Required database tables must be created manually.
- **Transcription language:** Audio transcription is configured for English.
- **Audio size:** Audio chunks must remain below the transcription API's 24 MB upload limit.
- **Visual coverage:** Frames are sampled at fixed intervals, with a maximum of 20 frames. Short events between sampled frames may be missed.
- **Visual accuracy:** Frame descriptions are generated by a vision model and may contain inaccuracies.
- **Document extraction:** Documents without extractable text are rejected. Scanned PDFs without a text layer are not OCR-processed.
- **Page citations:** DOCX, TXT, and Markdown files are treated as single-page documents. PDF pages and PPTX slides retain their respective numbering.
- **URL support:** Video URLs are processed through yt-dlp and are limited to supported downloadable sources.
- **Reprocessing:** Existing visual-description chunks may accumulate when the same video source is analysed repeatedly.