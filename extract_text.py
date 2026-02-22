# ============================================================
# FILE: extract_text.py
# PURPOSE: Extract and clean text from textbook PDFs
# SUBJECTS: OS, CN, ML
# PHASE: 2 - Text Extraction & Cleaning
# ============================================================

import os
import json
import fitz                        # PyMuPDF
import pdfplumber
from dotenv import load_dotenv
from tqdm import tqdm

# ── Load Environment ─────────────────────────────────────────
load_dotenv()
TEXTBOOKS_PATH = os.getenv("TEXTBOOKS_PATH", "/teamspace/studios/this_studio/Textbooks")

# ── Output folder for cleaned text ──────────────────────────
OUTPUT_DIR = "data/cleaned"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Supported Subjects ───────────────────────────────────────
SUBJECTS = ["OS", "CN", "ML"]


# ============================================================
# HELPER: Clean raw extracted text
# Removes noise like headers, footers, page numbers, etc.
# ============================================================
def clean_text(text: str) -> str:
    import re

    # Remove lines that are just numbers (page numbers)
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)

    # Remove excessive whitespace and blank lines
    text = re.sub(r'\n{3,}', '\n\n', text)

    # Remove lines shorter than 4 chars (usually noise/artifacts)
    lines = text.split('\n')
    lines = [line for line in lines if len(line.strip()) > 4 or line.strip() == '']

    # Strip leading/trailing whitespace per line
    lines = [line.strip() for line in lines]

    return '\n'.join(lines).strip()


# ============================================================
# METHOD 1: Extract using PyMuPDF (fitz) — fast & accurate
# ============================================================
def extract_with_pymupdf(pdf_path: str) -> list[dict]:
    """
    Extracts text page by page using PyMuPDF.
    Returns list of {page_num, text} dicts.
    """
    pages = []
    try:
        doc = fitz.open(pdf_path)
        for page_num in range(len(doc)):
            page = doc[page_num]
            # Extract text with layout preservation
            raw_text = page.get_text("text")
            cleaned = clean_text(raw_text)
            if cleaned:                        # Skip empty pages
                pages.append({
                    "page_num": page_num + 1,
                    "text": cleaned
                })
        doc.close()
    except Exception as e:
        print(f"  [PyMuPDF ERROR] {e}")
    return pages


# ============================================================
# METHOD 2: Extract using pdfplumber — better for tables/columns
# ============================================================
def extract_with_pdfplumber(pdf_path: str) -> list[dict]:
    """
    Fallback extractor using pdfplumber.
    Better for PDFs with complex layouts, tables, or columns.
    """
    pages = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                raw_text = page.extract_text()
                if raw_text:
                    cleaned = clean_text(raw_text)
                    if cleaned:
                        pages.append({
                            "page_num": page_num + 1,
                            "text": cleaned
                        })
    except Exception as e:
        print(f"  [pdfplumber ERROR] {e}")
    return pages


# ============================================================
# CORE: Process a single PDF file
# Tries PyMuPDF first, falls back to pdfplumber if needed
# ============================================================
def process_pdf(pdf_path: str, subject: str) -> dict:
    """
    Processes one PDF and returns structured extraction result.
    """
    filename = os.path.basename(pdf_path)
    print(f"\n📄 Processing: {filename} [{subject}]")

    # Try PyMuPDF first
    pages = extract_with_pymupdf(pdf_path)

    # If PyMuPDF gives very little text, fallback to pdfplumber
    total_text = " ".join([p["text"] for p in pages])
    if len(total_text.split()) < 100:
        print(f"  ⚠️  PyMuPDF got very little text, trying pdfplumber...")
        pages = extract_with_pdfplumber(pdf_path)

    print(f"  ✅ Extracted {len(pages)} pages | ~{len(total_text.split())} words")

    return {
        "subject": subject,
        "filename": filename,
        "pdf_path": pdf_path,
        "total_pages": len(pages),
        "pages": pages
    }


# ============================================================
# MAIN: Scan Textbooks folder & extract all PDFs
# Folder structure expected:
#   /Textbooks/OS/book.pdf
#   /Textbooks/CN/book.pdf
#   /Textbooks/ML/book.pdf
# Also handles PDFs directly in /Textbooks/ root
# ============================================================
def main():
    print("=" * 60)
    print("  Multi-Agent RAG — Text Extraction Phase")
    print("=" * 60)
    print(f"📁 Textbooks Path: {TEXTBOOKS_PATH}\n")

    all_results = []
    manifest = []                  # Dataset manifest for tracking all docs

    # ── Scan for PDFs ──────────────────────────────────────
    pdf_files = []                 # List of (pdf_path, subject)

    for subject in SUBJECTS:
        subject_path = os.path.join(TEXTBOOKS_PATH, subject)

        if os.path.isdir(subject_path):
            # PDFs inside subject subfolder
            for fname in os.listdir(subject_path):
                if fname.lower().endswith(".pdf"):
                    pdf_files.append((os.path.join(subject_path, fname), subject))
        else:
            # If no subject subfolders, scan root and guess subject from filename
            pass

    # Also scan root-level PDFs and assign subject from filename
    for fname in os.listdir(TEXTBOOKS_PATH):
        if fname.lower().endswith(".pdf"):
            # Try to detect subject from filename
            subject = "UNKNOWN"
            for s in SUBJECTS:
                if s.lower() in fname.lower():
                    subject = s
                    break
            pdf_files.append((os.path.join(TEXTBOOKS_PATH, fname), subject))

    if not pdf_files:
        print("❌ No PDF files found! Check your TEXTBOOKS_PATH in .env")
        return

    print(f"📚 Found {len(pdf_files)} PDF(s) to process:\n")
    for path, subj in pdf_files:
        print(f"   [{subj}] {os.path.basename(path)}")

    print()

    # ── Process each PDF ───────────────────────────────────
    for pdf_path, subject in tqdm(pdf_files, desc="Extracting PDFs"):
        result = process_pdf(pdf_path, subject)
        all_results.append(result)

        # Save cleaned text per document as JSON
        safe_name = os.path.basename(pdf_path).replace(".pdf", "").replace(" ", "_")
        out_file = os.path.join(OUTPUT_DIR, f"{subject}_{safe_name}.json")

        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        # Add to manifest
        manifest.append({
            "subject": subject,
            "filename": result["filename"],
            "pdf_path": pdf_path,
            "total_pages": result["total_pages"],
            "output_file": out_file
        })

    # ── Save Dataset Manifest ──────────────────────────────
    manifest_path = "data/dataset_manifest.json"
    os.makedirs("data", exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # ── Summary ────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  ✅ Extraction Complete!")
    print("=" * 60)
    print(f"  📄 PDFs Processed  : {len(all_results)}")
    print(f"  📁 Output Folder   : {OUTPUT_DIR}/")
    print(f"  📋 Manifest Saved  : {manifest_path}")
    print("=" * 60)
    print("\n▶️  Next Step: Run chunk_text.py")


if __name__ == "__main__":
    main()