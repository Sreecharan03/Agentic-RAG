# ============================================================
# FILE: orchestrator.py
# PURPOSE: Connects all 4 agents in sequence and runs the
#          complete Multi-Agent RAG pipeline
# PHASE: 5 - Multi-Agent Orchestration
# ============================================================

import time
from agents import (
    load_models,
    QueryUnderstandingAgent,
    RetrievalAgent,
    AnswerGenerationAgent,
    VerificationAgent
)


# ============================================================
# ORCHESTRATOR: Runs all 4 agents in sequence
# Flow: Query → Understand → Retrieve → Generate → Verify
# ============================================================
class Orchestrator:
    """
    Master controller that runs the full RAG pipeline.
    Initializes all agents once and reuses for every query.
    """

    def __init__(self):
        print("\n🚀 Initializing Multi-Agent RAG Orchestrator...")

        # ── Load all models once ─────────────────────────────
        self.embed_model, self.tokenizer, self.llm_model, self.qdrant_client = load_models()

        # ── Initialize all 4 agents ──────────────────────────
        self.query_agent      = QueryUnderstandingAgent()
        self.retrieval_agent  = RetrievalAgent(self.embed_model, self.qdrant_client)
        self.generation_agent = AnswerGenerationAgent(self.tokenizer, self.llm_model)
        self.verification_agent = VerificationAgent()

        print("\n✅ Orchestrator ready! All agents initialized.")
        print("=" * 60)

    def run(self, query: str) -> dict:
        """
        Runs the full pipeline for a given student query.

        Pipeline:
        1. QueryUnderstandingAgent  → understand & rewrite query
        2. RetrievalAgent           → fetch relevant chunks
        3. AnswerGenerationAgent    → generate grounded answer
        4. VerificationAgent        → verify & assign confidence

        Returns final result dict with answer, sources, confidence.
        """
        print(f"\n{'='*60}")
        print(f"  📥 Query: {query}")
        print(f"{'='*60}")

        start_time = time.time()

        # ── Agent 1: Query Understanding ─────────────────────
        print("\n[1/4] Query Understanding Agent...")
        query_result = self.query_agent.run(query)

        # ── Agent 2: Retrieval ────────────────────────────────
        print("\n[2/4] Retrieval Agent...")
        retrieval_result = self.retrieval_agent.run(query_result)

        # ── Agent 3: Answer Generation ────────────────────────
        print("\n[3/4] Answer Generation Agent...")
        generation_result = self.generation_agent.run(retrieval_result)

        # ── Agent 4: Verification ─────────────────────────────
        print("\n[4/4] Verification Agent...")
        final_result = self.verification_agent.run(generation_result)

        # ── Add timing ────────────────────────────────────────
        elapsed = round(time.time() - start_time, 2)
        final_result["response_time_sec"] = elapsed

        # ── Print final answer ────────────────────────────────
        self._print_result(final_result)

        return final_result

    def _print_result(self, result: dict):
        """Pretty prints the final result in terminal."""
        print(f"\n{'='*60}")
        print(f"  📤 FINAL ANSWER")
        print(f"{'='*60}")
        print(f"\n{result['answer']}")
        print(f"\n{'─'*60}")
        print(f"  📊 Confidence  : {result['confidence']} | {result['verdict']}")
        print(f"  ⏱️  Response    : {result['response_time_sec']}s")
        print(f"\n  📚 Sources:")
        for i, src in enumerate(result["sources"]):
            print(f"  [{i+1}] {src['subject']} | {src['source_file']} | "
                  f"Pages {src['page_range']} | Score {src['score']}")
        print(f"{'='*60}\n")


# ============================================================
# QUICK TEST: Run a few sample queries to verify pipeline
# ============================================================
def run_tests(orchestrator: Orchestrator):
    test_queries = [
        "What is normalization in database management systems?",
        "Explain the concept of deadlock in operating systems.",
        "What is overfitting in machine learning and how to prevent it?"
    ]

    print("\n" + "=" * 60)
    print("  🧪 Running Test Queries")
    print("=" * 60)

    for query in test_queries:
        result = orchestrator.run(query)
        print(f"\n✅ Test passed for: '{query[:50]}...'")
        print(f"   Verdict: {result['verdict']} | Time: {result['response_time_sec']}s\n")


# ============================================================
# MAIN: Initialize orchestrator and run test queries
# ============================================================
if __name__ == "__main__":
    # Initialize once
    orchestrator = Orchestrator()

    # Run test queries to verify full pipeline
    run_tests(orchestrator)

    # ── Interactive mode ──────────────────────────────────────
    print("\n💬 Entering interactive mode (type 'exit' to quit)")
    print("─" * 60)

    while True:
        try:
            query = input("\n📝 Your question: ").strip()
            if query.lower() in ["exit", "quit", "q"]:
                print("\n👋 Exiting. Goodbye!")
                break
            if not query:
                continue
            orchestrator.run(query)
        except KeyboardInterrupt:
            print("\n\n👋 Interrupted. Goodbye!")
            break