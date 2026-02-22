# Multi-Agent RAG Study Assistant (Agentic AI + Qdrant + Streamlit)

An end-to-end **agentic Retrieval-Augmented Generation (RAG)** system for academic Q&A over textbook PDFs.

This project is designed for learners and builders who want to understand:
- what Agentic AI is,
- how multi-agent orchestration works in practice,
- how to ingest PDFs into a vector database,
- and how to ship a complete local app with Streamlit.

---

## 1) What Is This Project?

This is a **4-agent RAG pipeline** focused on textbook-based question answering for:
- `DBMS`
- `Machine Learning (ML)`
- `Operating Systems (OS)`

It answers user questions by:
1. understanding and rewriting the query,
2. retrieving relevant textbook chunks from Qdrant,
3. generating an answer grounded in those chunks,
4. verifying confidence before returning final output.

It also includes a Streamlit tab to:
- upload new PDFs,
- run extraction + chunking + embedding,
- and automatically upsert into Qdrant.

---

## 2) Why This Is “Next-Level” Agentic Flow

Most basic RAG apps do:
- `query -> retrieve -> answer`

This project adds explicit agent responsibilities:
- **QueryUnderstandingAgent**: task understanding + subject routing + query rewriting
- **RetrievalAgent**: filtered semantic retrieval with metadata-aware search
- **AnswerGenerationAgent**: constrained generation from retrieved context only
- **VerificationAgent**: confidence scoring and hallucination risk checks

That separation gives:
- better debugging,
- clearer observability,
- safer grounded output,
- easier future upgrades per component.

---

## 3) High-Level Architecture

```mermaid
flowchart TD
    U[User Question] --> O[Orchestrator]
    O --> A1[Agent 1: Query Understanding]
    A1 --> A2[Agent 2: Retrieval]
    A2 --> Q[(Qdrant Vector DB)]
    Q --> A2
    A2 --> A3[Agent 3: Answer Generation]
    A3 --> A4[Agent 4: Verification]
    A4 --> R[Final Answer + Confidence + Sources]
```

### Data Ingestion Architecture

```mermaid
flowchart LR
    P[PDF Files] --> E[extract_text.py]
    E --> C[chunk_text.py]
    C --> I[embed_and_index.py]
    I --> Q[(Qdrant Collection)]
    Q --> A[agents.py RetrievalAgent]
```

### Streamlit Upload-to-Index Flow

```mermaid
flowchart TD
    UI[Upload PDF Tab] --> S[Save PDF to Textbooks/uploads]
    S --> X[Extract Pages + Clean Text]
    X --> K[Create Overlapping Chunks]
    K --> M[Update Manifests + all_chunks.json]
    M --> B[Generate Embeddings with BGE]
    B --> D[Delete Existing by source_file optional]
    D --> U[Upsert Points to Qdrant]
    U --> OK[Ready for New Queries]
```

---

## 4) Project Flow (Full Lifecycle)

1. Collect textbook PDFs.
2. Extract text page-wise and clean noise.
3. Chunk text with overlap for context continuity.
4. Embed chunks with BGE model.
5. Index vectors + payload metadata into Qdrant.
6. Run query orchestration across 4 agents.
7. Return grounded answer with source metadata and confidence.
8. Add new PDFs from Streamlit upload tab and re-index incrementally.

---

## 5) Core Files and How They Link

- `extract_text.py`
  - Extracts and cleans page text from PDFs.
  - Uses `PyMuPDF` first, falls back to `pdfplumber`.
  - Writes cleaned JSON into `data/cleaned/`.

- `chunk_text.py`
  - Reads cleaned files from manifest.
  - Creates sentence-aware overlapping chunks.
  - Writes per-doc chunks and `data/all_chunks.json`.

- `embed_and_index.py`
  - Loads BGE embedding model.
  - Creates/uses Qdrant collection.
  - Embeds all chunks and upserts points into Qdrant.

- `agents.py`
  - Loads runtime models (BGE + Gemma + Qdrant client).
  - Defines all 4 agents.
  - Handles retrieval filtering, generation, and verification logic.

- `orchestrator.py`
  - Connects agents in strict sequence.
  - Adds timing and final structured response.

- `app.py`
  - Streamlit UI.
  - Chat tab for Q&A.
  - Upload tab for PDF -> preprocess -> embed -> Qdrant auto-index.

---

## 6) Agent-by-Agent Strategy

## Agent 1: Query Understanding
- Detects probable subject from keyword signals.
- Classifies question type (`definition`, `explanation`, `comparison`, etc.).
- Rewrites query as `<SUBJECT> concept: <original query>` to improve retrieval quality.

## Agent 2: Retrieval
- Embeds rewritten query using BGE.
- Applies subject filter in Qdrant payload when available.
- Retrieves top-k relevant chunks with metadata:
  - `subject`
  - `source_file`
  - `page_range`
  - `score`

## Agent 3: Answer Generation
- Builds strict prompt with retrieved chunks.
- Instructs model to avoid outside knowledge.
- Uses Gemma 2 9B for grounded answer generation.

## Agent 4: Verification
- Computes retrieval-score average.
- Computes lexical overlap between answer and retrieved context.
- Detects refusal patterns.
- Produces confidence + verdict:
  - `HIGH_CONFIDENCE`
  - `MEDIUM_CONFIDENCE`
  - `LOW_CONFIDENCE`
  - `NOT_FOUND`

---

## 7) Model Stack

- **Embedding model**: `BAAI/bge-large-en-v1.5`
  - Used for vector embeddings of chunks and queries.

- **LLM model**: `google/gemma-2-9b-it`
  - Used for grounded final answer generation.

- **Vector DB**: `Qdrant`
  - Stores embeddings + payload metadata.
  - Retrieval uses semantic similarity + optional subject filter.

---

## 8) Supported Input Types

## Query Inputs (Chat)
You can ask:
- definitions: “What is normalization in DBMS?”
- explanations: “Explain deadlock in OS”
- comparisons: “Difference between process and thread”
- procedures: “How to prevent overfitting?”
- examples: “Give an example of ACID violation”

## PDF Inputs (Upload Tab)
- Upload one or more `.pdf` files.
- Choose subject manually (`DBMS`, `ML`, `OS`) or `AUTO`.
- Optional replace mode removes existing vectors for same `source_file`.

---

## 9) Setup and Run

## Prerequisites
- Python 3.10+ (project currently running on 3.12 environment)
- Qdrant instance (cloud/local) with API key if needed
- Hugging Face token for model download
- GPU recommended for Gemma 2 9B

## Install

```bash
pip install -r requirements.txt
```

## Environment (`.env`)

Create `.env` with at least:

```env
hf_token=YOUR_HF_TOKEN
QDRANT_URL=YOUR_QDRANT_URL
QDRANT_API_KEY=YOUR_QDRANT_API_KEY
QDRANT_COLLECTION=multi_agent_rag
TEXTBOOKS_PATH=/teamspace/studios/this_studio/Textbooks
```

## Build Index (initial dataset)

```bash
python extract_text.py
python chunk_text.py
python embed_and_index.py
```

## Run CLI Orchestrator

```bash
python orchestrator.py
```

## Run Streamlit App

```bash
streamlit run app.py
```

---

## 10) Streamlit Features

- **Tab 1: Ask Questions**
  - conversational Q&A
  - confidence badges
  - subject tag
  - source citations with page ranges

- **Tab 2: Upload PDF**
  - upload one/multiple PDFs
  - auto extraction/chunking/embedding/upsert
  - progress indicator
  - success/failure summary

---

## 11) Data and Metadata Layout

- `Textbooks/`  
  - source PDFs
- `Textbooks/uploads/`  
  - user-uploaded PDFs from Streamlit
- `data/cleaned/`  
  - page-wise cleaned text JSON per document
- `data/chunks/`  
  - chunk files per document
- `data/all_chunks.json`  
  - consolidated chunk list
- `data/dataset_manifest.json`  
  - document-level manifest
- `data/chunk_manifest.json`  
  - chunk-file manifest

---

## 12) Qdrant Point Payload Schema

Each indexed point stores:
- `chunk_id`
- `subject`
- `source_file`
- `page_range`
- `word_count`
- `text`

The retrieval filter uses payload key `subject`, so payload index for `subject` should exist.

---

## 13) Typical End-to-End Sequence

```mermaid
sequenceDiagram
    participant User
    participant UI as Streamlit UI
    participant Orch as Orchestrator
    participant Q1 as Query Agent
    participant R as Retrieval Agent
    participant QDB as Qdrant
    participant G as Generation Agent
    participant V as Verification Agent

    User->>UI: Ask question
    UI->>Orch: run(query)
    Orch->>Q1: analyze + rewrite
    Q1-->>Orch: subject, type, rewritten_query
    Orch->>R: retrieve(rewritten_query)
    R->>QDB: vector search (+ optional subject filter)
    QDB-->>R: top-k chunks
    R-->>Orch: retrieved chunks
    Orch->>G: generate grounded answer
    G-->>Orch: answer
    Orch->>V: verify confidence
    V-->>Orch: verdict + confidence
    Orch-->>UI: answer + sources + confidence
```

---

## 14) Troubleshooting

## 1) `QdrantClient has no attribute search`
- Your qdrant client version uses `query_points`.
- This repo already includes compatibility handling in retrieval logic.

## 2) `Bad request: Index required but not found for "subject"`
- Create payload index for `subject` as `keyword`.
- Current model-loading path already ensures index creation.

## 3) `torch_dtype is deprecated! Use dtype instead`
- Warning only; does not break execution.
- You can replace `torch_dtype=` with `dtype=` in model loading.

## 4) Python 3.12 + qdrant/protobuf import TypeError
- Repo includes a compatibility shim before importing qdrant client.

## 5) Empty retrieval / low confidence
- Verify PDFs were indexed.
- Check `data/all_chunks.json` is populated.
- Confirm `QDRANT_COLLECTION` points to the active collection.

---

## 15) What Makes This Useful for Beginners

If someone is new to Agentic AI, this project demonstrates:
- decomposition of one “AI task” into specialized agents,
- modular orchestration patterns,
- retrieval grounding and confidence scoring,
- production-style ingestion + UI + vector DB integration.

It is a practical blueprint for building robust domain assistants beyond simple chatbots.

---

## 16) Future Upgrade Ideas

- add reranker between retrieval and generation
- hybrid retrieval (dense + keyword/BM25)
- citation sentence-level alignment
- async batched embedding for faster ingestion
- experiment tracking for confidence calibration
- multi-user auth + per-course collections

---

## 17) Quick Command Cheatsheet

```bash
# Build index from textbook folder
python extract_text.py
python chunk_text.py
python embed_and_index.py

# Run orchestrator tests + interactive mode
python orchestrator.py

# Run Streamlit app
streamlit run app.py
```

