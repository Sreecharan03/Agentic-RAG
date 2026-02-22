# ============================================================
# FILE: chunk_text.py
# PURPOSE: Smart chunking of extracted textbook text
# SUBJECTS: DBMS, ML, OS
# PHASE: 3 - Text Chunking
# ============================================================

import os
import json
import re
import nltk
from tqdm import tqdm

# ── Download NLTK sentence tokenizer ────────────────────────
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)

# ── Paths ────────────────────────────────────────────────────
CLEANED_DIR   = "data/cleaned"           # Output from extract_text.py
OUTPUT_DIR    = "data/chunks"            # Where chunks will be saved
MANIFEST_PATH = "data/dataset_manifest.json"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Chunking Config ──────────────────────────────────────────
# For technical textbooks, larger chunks preserve more context
CHUNK_SIZE    = 500        # Target words per chunk
CHUNK_OVERLAP = 100        # Overlapping words between chunks (preserves context at boundaries)
MIN_CHUNK_LEN = 80         # Skip chunks smaller than this (likely noise)

# ── Subject Detection from filename ─────────────────────────
SUBJECT_KEYWORDS = {
    "DBMS": ["database", "dbms", "sql", "relational"],
    "ML":   ["machine learning", "machine_learning", "ml", "python"],
    "OS":   ["operating system", "operating_system", "os"],
}

def detect_subject(filename: str) -> str:
    fname_lower = filename.lower()
    for subject, keywords in SUBJECT_KEYWORDS.items():
        for kw in keywords:
            if kw in fname_lower:
                return subject
    return "UNKNOWN"


# ============================================================
# HELPER: Split text into sentences using NLTK
# ============================================================
def split_into_sentences(text: str) -> list[str]:
    sentences = nltk.sent_tokenize(text)
    # Further split on newlines inside sentences (common in PDFs)
    result = []
    for sent in sentences:
        parts = sent.split('\n')
        result.extend([p.strip() for p in parts if p.strip()])
    return result


# ============================================================
# CORE: Create overlapping word-level chunks from sentences
# Strategy: Fill chunk up to CHUNK_SIZE words, then overlap
# by carrying last CHUNK_OVERLAP words into next chunk
# This ensures concepts split across pages are still retrievable
# ============================================================
def create_chunks(pages: list[dict], subject: str, filename: str) -> list[dict]:
    chunks      = []
    chunk_id    = 0
    word_buffer = []       # Rolling buffer of (word, page_num) tuples
    sentence_buffer = []   # For building clean chunk text

    def words_in_buffer():
        return len(word_buffer)

    def flush_chunk(force=False):
        nonlocal chunk_id
        if words_in_buffer() < MIN_CHUNK_LEN and not force:
            return

        # Build chunk text from sentence buffer
        chunk_text = " ".join(sentence_buffer).strip()
        if len(chunk_text.split()) < MIN_CHUNK_LEN:
            return

        # Get page range covered by this chunk
        pages_covered = list(set([w[1] for w in word_buffer]))
        pages_covered.sort()

        chunks.append({
            "chunk_id"    : f"{subject}_{chunk_id:05d}",
            "subject"     : subject,
            "source_file" : filename,
            "page_range"  : [pages_covered[0], pages_covered[-1]],
            "word_count"  : len(chunk_text.split()),
            "text"        : chunk_text
        })
        chunk_id += 1

    # ── Process page by page ─────────────────────────────────
    for page in pages:
        page_num = page["page_num"]
        page_text = page["text"]

        sentences = split_into_sentences(page_text)

        for sentence in sentences:
            words = sentence.split()
            if not words:
                continue

            # Add sentence to buffers
            sentence_buffer.append(sentence)
            word_buffer.extend([(w, page_num) for w in words])

            # Once buffer hits CHUNK_SIZE, flush and overlap
            if words_in_buffer() >= CHUNK_SIZE:
                flush_chunk()

                # Keep last CHUNK_OVERLAP words for next chunk (sliding window)
                overlap_words  = word_buffer[-CHUNK_OVERLAP:]
                overlap_text   = " ".join([w[0] for w in overlap_words])
                word_buffer    = overlap_words
                sentence_buffer = [overlap_text]   # Restart with overlap text

    # ── Flush remaining buffer ───────────────────────────────
    if word_buffer:
        flush_chunk(force=True)

    return chunks


# ============================================================
# MAIN: Load all cleaned JSONs and chunk them
# ============================================================
def main():
    print("=" * 60)
    print("  Multi-Agent RAG — Text Chunking Phase")
    print("=" * 60)

    # Load manifest to get all cleaned files
    with open(MANIFEST_PATH, "r") as f:
        manifest = json.load(f)

    all_chunks      = []
    chunk_manifest  = []

    for doc in tqdm(manifest, desc="Chunking documents"):
        out_file = doc["output_file"]

        if not os.path.exists(out_file):
            print(f"\n⚠️  Skipping {doc['filename']} — cleaned file not found")
            continue

        with open(out_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        pages    = data["pages"]
        filename = data["filename"]
        subject  = detect_subject(filename)

        if not pages:
            print(f"\n⚠️  Skipping {filename} — 0 pages extracted")
            continue

        print(f"\n📄 Chunking: {filename} [{subject}] | {len(pages)} pages")

        chunks = create_chunks(pages, subject, filename)

        print(f"   ✅ Created {len(chunks)} chunks | avg {sum(c['word_count'] for c in chunks)//max(len(chunks),1)} words/chunk")

        # Save chunks per document
        safe_name   = filename.replace(".pdf", "").replace(" ", "_")[:50]
        chunk_file  = os.path.join(OUTPUT_DIR, f"{subject}_{safe_name}_chunks.json")

        with open(chunk_file, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)

        all_chunks.extend(chunks)

        chunk_manifest.append({
            "subject"      : subject,
            "filename"     : filename,
            "total_chunks" : len(chunks),
            "chunk_file"   : chunk_file
        })

    # ── Save master chunks file ──────────────────────────────
    master_path = "data/all_chunks.json"
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    # ── Save chunk manifest ──────────────────────────────────
    chunk_manifest_path = "data/chunk_manifest.json"
    with open(chunk_manifest_path, "w", encoding="utf-8") as f:
        json.dump(chunk_manifest, f, ensure_ascii=False, indent=2)

    # ── Summary ──────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  ✅ Chunking Complete!")
    print("=" * 60)
    print(f"  📚 Documents Chunked : {len(chunk_manifest)}")
    print(f"  🧩 Total Chunks      : {len(all_chunks)}")
    print(f"  📁 Output Folder     : {OUTPUT_DIR}/")
    print(f"  📋 Master Chunks     : {master_path}")
    print("=" * 60)
    print("\n▶️  Next Step: Run embed_and_index.py")


if __name__ == "__main__":
    main()