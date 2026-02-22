# ============================================================
# FILE: agents.py
# PURPOSE: Four specialized agents for Multi-Agent RAG system
#          1. Query Understanding Agent
#          2. Retrieval Agent
#          3. Answer Generation Agent (Gemma 2 9B fp32)
#          4. Verification Agent
# PHASE: 5 - Multi-Agent Orchestration
# ============================================================

import os
import torch
import re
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
from transformers import AutoTokenizer, AutoModelForCausalLM

# ── Load Environment ─────────────────────────────────────────
load_dotenv()

HF_TOKEN        = os.getenv("hf_token")
QDRANT_URL      = os.getenv("QDRANT_URL").split("#")[0].strip()
QDRANT_API_KEY  = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "multi_agent_rag")

# ── Model Config ─────────────────────────────────────────────
EMBED_MODEL_NAME = "BAAI/bge-large-en-v1.5"
LLM_MODEL_NAME   = "google/gemma-2-9b-it"
TOP_K_CHUNKS     = 5              # Number of chunks to retrieve per query
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# ── Device ───────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ============================================================
# MODEL LOADER: Load once, reuse across agents
# Call this in orchestrator.py to initialize all models
# ============================================================
def load_models():
    """
    Loads embedding model and LLM once.
    Returns (embed_model, llm_tokenizer, llm_model, qdrant_client)
    """
    print("\n" + "=" * 60)
    print("  Loading Models — Please wait...")
    print("=" * 60)

    # ── Embedding Model ──────────────────────────────────────
    print(f"\n📦 Loading embedding model: {EMBED_MODEL_NAME}")
    embed_model = SentenceTransformer(
        EMBED_MODEL_NAME,
        token=HF_TOKEN,
        device=DEVICE
    )
    print(f"   ✅ Embedding model ready on {DEVICE}")

    # ── Gemma 2 9B in fp32 ───────────────────────────────────
    print(f"\n📦 Loading LLM: {LLM_MODEL_NAME} [fp32]")
    print(f"   This may take a few minutes on first load...")

    tokenizer = AutoTokenizer.from_pretrained(
        LLM_MODEL_NAME,
        token=HF_TOKEN
    )

    llm_model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL_NAME,
        token=HF_TOKEN,
        torch_dtype=torch.float32,       # Full precision fp32
        device_map="auto"                # Auto-distribute across L40S GPU
    )
    llm_model.eval()                     # Set to inference mode
    print(f"   ✅ LLM ready!")

    # ── Qdrant Client ────────────────────────────────────────
    print(f"\n🔗 Connecting to Qdrant...")
    qdrant_client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY
    )
    # Ensure payload index exists for filtered retrieval by subject.
    from qdrant_client.http.models import PayloadSchemaType
    qdrant_client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="subject",
        field_schema=PayloadSchemaType.KEYWORD,
        wait=True
    )
    print(f"   ✅ Qdrant connected!")

    print("\n✅ All models loaded successfully!")
    print("=" * 60)

    return embed_model, tokenizer, llm_model, qdrant_client


# ============================================================
# AGENT 1: Query Understanding Agent
# PURPOSE: Understand the student query — detect subject,
#          question type, and rewrite for better retrieval
# ============================================================
class QueryUnderstandingAgent:
    """
    Analyzes the incoming student question.
    - Detects which subject it belongs to (DBMS, ML, OS)
    - Classifies question type (definition, explanation, comparison, etc.)
    - Rewrites query for better semantic search
    """

    SUBJECT_KEYWORDS = {
        "DBMS": [
            "database", "sql", "table", "query", "normalization",
            "transaction", "dbms", "relation", "schema", "index",
            "join", "primary key", "foreign key", "acid"
        ],
        "ML": [
            "machine learning", "model", "training", "algorithm",
            "neural network", "classification", "regression", "feature",
            "dataset", "accuracy", "overfitting", "gradient", "python",
            "supervised", "unsupervised", "clustering", "decision tree"
        ],
        "OS": [
            "operating system", "process", "thread", "memory",
            "scheduling", "deadlock", "semaphore", "kernel", "cpu",
            "paging", "segmentation", "file system", "interrupt",
            "virtual memory", "mutex", "concurrency", "ipc"
        ]
    }

    QUESTION_TYPES = {
        "definition"  : ["what is", "define", "what are", "meaning of"],
        "explanation" : ["explain", "how does", "describe", "elaborate"],
        "comparison"  : ["difference between", "compare", "vs", "versus"],
        "example"     : ["example", "give an example", "illustrate"],
        "procedure"   : ["how to", "steps", "process of", "procedure"],
        "reason"      : ["why", "reason", "cause", "purpose of"]
    }

    def run(self, query: str) -> dict:
        """
        Analyzes query and returns structured understanding.
        """
        query_lower = query.lower()

        # ── Detect Subject ───────────────────────────────────
        subject_scores = {}
        for subject, keywords in self.SUBJECT_KEYWORDS.items():
            score = sum(1 for kw in keywords if kw in query_lower)
            subject_scores[subject] = score

        detected_subject = max(subject_scores, key=subject_scores.get)
        # If no keywords matched, set to ALL (search across all subjects)
        if subject_scores[detected_subject] == 0:
            detected_subject = "ALL"

        # ── Detect Question Type ─────────────────────────────
        detected_type = "general"
        for qtype, patterns in self.QUESTION_TYPES.items():
            if any(p in query_lower for p in patterns):
                detected_type = qtype
                break

        # ── Rewrite Query for Better Retrieval ───────────────
        # Add subject context to improve embedding search
        if detected_subject != "ALL":
            rewritten_query = f"{detected_subject} concept: {query}"
        else:
            rewritten_query = query

        result = {
            "original_query"  : query,
            "rewritten_query" : rewritten_query,
            "detected_subject": detected_subject,
            "question_type"   : detected_type,
            "subject_scores"  : subject_scores
        }

        print(f"\n🧠 [Query Agent] Subject: {detected_subject} | Type: {detected_type}")
        print(f"   Rewritten: {rewritten_query}")

        return result


# ============================================================
# AGENT 2: Retrieval Agent
# PURPOSE: Fetch the most relevant chunks from Qdrant
#          using semantic similarity search
# ============================================================
class RetrievalAgent:
    """
    Retrieves top-K relevant chunks from Qdrant vector DB.
    Uses BAAI/bge-large-en-v1.5 embeddings for semantic search.
    Optionally filters by subject for focused retrieval.
    """

    def __init__(self, embed_model: SentenceTransformer, qdrant_client: QdrantClient):
        self.embed_model   = embed_model
        self.qdrant_client = qdrant_client

    def run(self, query_result: dict, top_k: int = TOP_K_CHUNKS) -> dict:
        """
        Retrieves relevant chunks based on query understanding result.
        """
        rewritten_query  = query_result["rewritten_query"]
        detected_subject = query_result["detected_subject"]

        # ── Embed the query ──────────────────────────────────
        query_embedding = self.embed_model.encode(
            BGE_QUERY_PREFIX + rewritten_query,
            normalize_embeddings=True
        )

        # ── Build subject filter if subject detected ─────────
        search_filter = None
        if detected_subject != "ALL":
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            search_filter = Filter(
                must=[
                    FieldCondition(
                        key="subject",
                        match=MatchValue(value=detected_subject)
                    )
                ]
            )

        # ── Search Qdrant ────────────────────────────────────
        # Newer qdrant-client versions use query_points(); keep a fallback
        # for older versions that still expose search().
        if hasattr(self.qdrant_client, "query_points"):
            results = self.qdrant_client.query_points(
                collection_name=COLLECTION_NAME,
                query=query_embedding.tolist(),
                query_filter=search_filter,
                limit=top_k,
                with_payload=True
            ).points
        else:
            results = self.qdrant_client.search(
                collection_name=COLLECTION_NAME,
                query_vector=query_embedding.tolist(),
                query_filter=search_filter,
                limit=top_k,
                with_payload=True
            )

        # ── Format retrieved chunks ──────────────────────────
        retrieved_chunks = []
        for r in results:
            retrieved_chunks.append({
                "chunk_id"   : r.payload["chunk_id"],
                "subject"    : r.payload["subject"],
                "source_file": r.payload["source_file"],
                "page_range" : r.payload["page_range"],
                "text"       : r.payload["text"],
                "score"      : round(r.score, 4)
            })

        print(f"\n🔍 [Retrieval Agent] Retrieved {len(retrieved_chunks)} chunks")
        for i, c in enumerate(retrieved_chunks):
            print(f"   [{i+1}] Score: {c['score']} | {c['subject']} | Pages {c['page_range']}")

        return {
            "query"           : query_result["original_query"],
            "retrieved_chunks": retrieved_chunks,
            "detected_subject": detected_subject
        }


# ============================================================
# AGENT 3: Answer Generation Agent
# PURPOSE: Generate a grounded answer using Gemma 2 9B
#          strictly from the retrieved chunks (no hallucination)
# ============================================================
class AnswerGenerationAgent:
    """
    Generates answers using Gemma 2 9B in fp32.
    Strictly uses retrieved chunks as context.
    Designed to prevent hallucination with explicit prompting.
    """

    def __init__(self, tokenizer, llm_model):
        self.tokenizer = tokenizer
        self.llm_model = llm_model

    def _build_prompt(self, query: str, chunks: list[dict]) -> str:
        """
        Builds a structured prompt for Gemma 2 9B.
        Uses clear instructions to prevent hallucination.
        """
        # Build context from retrieved chunks
        context_parts = []
        for i, chunk in enumerate(chunks):
            context_parts.append(
                f"[Source {i+1} | {chunk['subject']} | "
                f"{chunk['source_file']} | Pages {chunk['page_range']}]\n"
                f"{chunk['text']}"
            )
        context = "\n\n---\n\n".join(context_parts)

        prompt = f"""<start_of_turn>user
You are an expert academic assistant for college students studying DBMS, Machine Learning, and Operating Systems.

STRICT INSTRUCTIONS:
- Answer ONLY using the provided context below
- Do NOT use any outside knowledge
- If the answer is not in the context, say "I could not find this in the provided textbook content"
- Be clear, structured and student-friendly
- Cite which source(s) you used in your answer

CONTEXT FROM TEXTBOOKS:
{context}

STUDENT QUESTION:
{query}
<end_of_turn>
<start_of_turn>model
"""
        return prompt

    def run(self, retrieval_result: dict) -> dict:
        """
        Generates answer from retrieved chunks using Gemma 2 9B.
        """
        query  = retrieval_result["query"]
        chunks = retrieval_result["retrieved_chunks"]

        if not chunks:
            return {
                "query"     : query,
                "answer"    : "No relevant content found in the textbooks for this query.",
                "chunks"    : chunks,
                "confidence": 0.0
            }

        # ── Build prompt ─────────────────────────────────────
        prompt = self._build_prompt(query, chunks)

        # ── Tokenize ─────────────────────────────────────────
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=4096
        ).to(DEVICE)

        # ── Generate ─────────────────────────────────────────
        print(f"\n✍️  [Answer Agent] Generating answer with {LLM_MODEL_NAME}...")
        with torch.no_grad():
            outputs = self.llm_model.generate(
                **inputs,
                max_new_tokens=512,          # Max answer length
                temperature=0.2,             # Low temp = focused, factual answers
                do_sample=True,
                top_p=0.9,
                repetition_penalty=1.1,      # Avoid repetition
                pad_token_id=self.tokenizer.eos_token_id
            )

        # ── Decode only new tokens ────────────────────────────
        generated = outputs[0][inputs["input_ids"].shape[1]:]
        answer    = self.tokenizer.decode(generated, skip_special_tokens=True).strip()

        print(f"   ✅ Answer generated ({len(answer.split())} words)")

        return {
            "query"     : query,
            "answer"    : answer,
            "chunks"    : chunks,
            "confidence": None    # Will be set by Verification Agent
        }


# ============================================================
# AGENT 4: Verification Agent
# PURPOSE: Check answer quality and assign confidence score
#          based on chunk relevance and answer grounding
# ============================================================
class VerificationAgent:
    """
    Verifies the generated answer quality.
    - Checks if answer is grounded in retrieved chunks
    - Assigns confidence score (0.0 - 1.0)
    - Flags potential hallucinations
    """

    def run(self, generation_result: dict) -> dict:
        """
        Verifies answer and returns final result with confidence.
        """
        answer = generation_result["answer"]
        chunks = generation_result["chunks"]
        query  = generation_result["query"]

        if not chunks or not answer:
            return {**generation_result, "confidence": 0.0, "verdict": "NO_CONTENT"}

        # ── Score 1: Retrieval score average ─────────────────
        avg_retrieval_score = sum(c["score"] for c in chunks) / len(chunks)

        # ── Score 2: Keyword overlap between answer & chunks ─
        answer_words = set(answer.lower().split())
        chunk_words  = set(" ".join(c["text"] for c in chunks).lower().split())
        # Remove common stop words for better signal
        stop_words   = {"the", "a", "an", "is", "it", "in", "of", "to", "and", "or", "for"}
        answer_words -= stop_words
        chunk_words  -= stop_words

        if answer_words:
            overlap_score = len(answer_words & chunk_words) / len(answer_words)
        else:
            overlap_score = 0.0

        # ── Score 3: Check if answer is not a refusal ────────
        refusal_phrases = ["could not find", "not in the context", "no information"]
        is_refusal      = any(p in answer.lower() for p in refusal_phrases)
        content_score   = 0.0 if is_refusal else 1.0

        # ── Final Confidence Score (weighted) ────────────────
        confidence = round(
            (avg_retrieval_score * 0.4) +
            (overlap_score       * 0.4) +
            (content_score       * 0.2),
            3
        )

        # ── Verdict ──────────────────────────────────────────
        if confidence >= 0.7:
            verdict = "HIGH_CONFIDENCE"
        elif confidence >= 0.5:
            verdict = "MEDIUM_CONFIDENCE"
        elif is_refusal:
            verdict = "NOT_FOUND"
        else:
            verdict = "LOW_CONFIDENCE"

        print(f"\n✅ [Verification Agent]")
        print(f"   Retrieval Score : {avg_retrieval_score:.3f}")
        print(f"   Overlap Score   : {overlap_score:.3f}")
        print(f"   Confidence      : {confidence:.3f} | {verdict}")

        return {
            "query"     : query,
            "answer"    : answer,
            "chunks"    : chunks,
            "confidence": confidence,
            "verdict"   : verdict,
            "sources"   : [
                {
                    "subject"    : c["subject"],
                    "source_file": c["source_file"],
                    "page_range" : c["page_range"],
                    "score"      : c["score"]
                }
                for c in chunks
            ]
        }
