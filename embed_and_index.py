# ============================================================
# FILE: embed_and_index.py
# PURPOSE: Embed chunks using BAAI/bge-large-en-v1.5 and
#          index them into Qdrant vector database
# PHASE: 4 - Embeddings & Vector Indexing
# ============================================================

import os
import json
import torch
from tqdm import tqdm
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# Compatibility shim for qdrant-client on some Python/protobuf combos where
# grpc enum wrappers do not support PEP 604 unions in annotations.
try:
    from google.protobuf.internal.enum_type_wrapper import EnumTypeWrapper
    EnumTypeWrapper.__or__ = lambda self, other: self
    EnumTypeWrapper.__ror__ = lambda self, other: self
except Exception:
    pass

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct
)

# ── Load Environment ─────────────────────────────────────────
load_dotenv()

HF_TOKEN         = os.getenv("hf_token")
QDRANT_URL       = os.getenv("QDRANT_URL").split("#")[0].strip()   # Remove inline comment
QDRANT_API_KEY   = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME  = os.getenv("QDRANT_COLLECTION", "multi_agent_rag")

# ── Paths ────────────────────────────────────────────────────
CHUNKS_PATH = "data/all_chunks.json"

# ── Embedding Config ─────────────────────────────────────────
EMBED_MODEL_NAME = "BAAI/bge-large-en-v1.5"
EMBED_DIMENSION  = 1024          # bge-large-en-v1.5 output dimension
BATCH_SIZE       = 32            # Chunks per embedding batch

# ── BGE prompt prefix (improves retrieval accuracy) ─────────
# BAAI/bge models work best with this prefix for indexing
BGE_PASSAGE_PREFIX = "Represent this sentence for searching relevant passages: "


# ============================================================
# STEP 1: Load embedding model from HuggingFace
# ============================================================
def load_embedding_model():
    print(f"\n📦 Loading embedding model: {EMBED_MODEL_NAME}")
    print(f"   Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

    model = SentenceTransformer(
        EMBED_MODEL_NAME,
        token=HF_TOKEN,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"   ✅ Embedding model loaded!")
    return model


# ============================================================
# STEP 2: Connect to Qdrant
# ============================================================
def connect_qdrant():
    print(f"\n🔗 Connecting to Qdrant...")
    print(f"   URL: {QDRANT_URL}")

    client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY
    )

    # Test connection
    collections = client.get_collections()
    print(f"   ✅ Connected! Existing collections: {[c.name for c in collections.collections]}")
    return client


# ============================================================
# STEP 3: Create Qdrant collection if not exists
# ============================================================
def setup_collection(client: QdrantClient):
    existing = [c.name for c in client.get_collections().collections]

    if COLLECTION_NAME in existing:
        print(f"\n📂 Collection '{COLLECTION_NAME}' already exists — skipping creation")
        print(f"   ⚠️  If you want to re-index, delete the collection first in Qdrant dashboard")
        return

    print(f"\n📂 Creating collection: '{COLLECTION_NAME}'")
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=EMBED_DIMENSION,
            distance=Distance.COSINE      # Cosine similarity for semantic search
        )
    )
    print(f"   ✅ Collection created with dimension {EMBED_DIMENSION}, COSINE distance")


# ============================================================
# STEP 4: Embed chunks in batches and upload to Qdrant
# ============================================================
def embed_and_upload(client: QdrantClient, model: SentenceTransformer, chunks: list[dict]):
    print(f"\n🚀 Starting embedding & upload of {len(chunks)} chunks...")
    print(f"   Batch size : {BATCH_SIZE}")
    print(f"   Dimension  : {EMBED_DIMENSION}")

    total_uploaded = 0

    # Process in batches
    for batch_start in tqdm(range(0, len(chunks), BATCH_SIZE), desc="Embedding & Uploading"):
        batch = chunks[batch_start: batch_start + BATCH_SIZE]

        # Prepare texts with BGE prefix for better retrieval
        texts = [BGE_PASSAGE_PREFIX + chunk["text"] for chunk in batch]

        # Generate embeddings
        embeddings = model.encode(
            texts,
            normalize_embeddings=True,    # Normalize for cosine similarity
            show_progress_bar=False
        )

        # Build Qdrant points
        points = []
        for i, (chunk, embedding) in enumerate(zip(batch, embeddings)):
            point = PointStruct(
                id=batch_start + i,       # Unique integer ID
                vector=embedding.tolist(),
                payload={                 # Metadata stored alongside vector
                    "chunk_id"   : chunk["chunk_id"],
                    "subject"    : chunk["subject"],
                    "source_file": chunk["source_file"],
                    "page_range" : chunk["page_range"],
                    "word_count" : chunk["word_count"],
                    "text"       : chunk["text"]      # Store full text for retrieval
                }
            )
            points.append(point)

        # Upload batch to Qdrant
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points
        )
        total_uploaded += len(points)

    return total_uploaded


# ============================================================
# STEP 5: Verify upload with a test query
# ============================================================
def verify_upload(client: QdrantClient, model: SentenceTransformer):
    print(f"\n🔍 Verifying upload with test query...")

    test_query = "What is a process in operating systems?"
    query_embedding = model.encode(
        test_query,
        normalize_embeddings=True
    )

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_embedding,
        limit=5
    ).points
    print(f"\n   Test Query: '{test_query}'")
    print(f"   Top 3 Results:")
    for i, r in enumerate(results):
        print(f"\n   [{i+1}] Score: {r.score:.4f}")
        print(f"        Subject : {r.payload['subject']}")
        print(f"        Source  : {r.payload['source_file']}")
        print(f"        Pages   : {r.payload['page_range']}")
        print(f"        Preview : {r.payload['text'][:150]}...")


# ============================================================
# MAIN
# ============================================================
def main():
    print("=" * 60)
    print("  Multi-Agent RAG — Embedding & Indexing Phase")
    print("=" * 60)

    # ── Load chunks ──────────────────────────────────────────
    print(f"\n📂 Loading chunks from: {CHUNKS_PATH}")
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    print(f"   ✅ Loaded {len(chunks)} chunks")

    # ── Subject breakdown ────────────────────────────────────
    from collections import Counter
    subject_counts = Counter(c["subject"] for c in chunks)
    print(f"\n   Subject breakdown:")
    for subj, count in subject_counts.items():
        print(f"   [{subj}] {count} chunks")

    # ── Load model ───────────────────────────────────────────
    model = load_embedding_model()

    # ── Connect Qdrant ───────────────────────────────────────
    client = connect_qdrant()

    # ── Setup collection ─────────────────────────────────────
    setup_collection(client)

    # ── Embed & Upload ───────────────────────────────────────
    total = embed_and_upload(client, model, chunks)

    # ── Verify ───────────────────────────────────────────────
    verify_upload(client, model)

    # ── Summary ──────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  ✅ Embedding & Indexing Complete!")
    print("=" * 60)
    print(f"  🧩 Total Chunks Uploaded : {total}")
    print(f"  📦 Embedding Model       : {EMBED_MODEL_NAME}")
    print(f"  🗄️  Qdrant Collection     : {COLLECTION_NAME}")
    print(f"  🌐 Qdrant URL            : {QDRANT_URL}")
    print("=" * 60)
    print("\n▶️  Next Step: Run agents.py")


if __name__ == "__main__":
    main()
