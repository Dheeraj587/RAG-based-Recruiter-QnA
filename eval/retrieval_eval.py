# Lightweight retrieval metric helpers; adapt TEST_CASES to your document names.
from rag_assesment.pipeline import ask
def recall_at_k(retrieved, expected, k=5):
    return len(set(retrieved[:k]) & set(expected)) / max(len(set(expected)), 1)
def reciprocal_rank(retrieved, expected):
    for rank, source in enumerate(retrieved, 1):
        if source in set(expected): return 1 / rank
    return 0.0
TEST_CASES = [{"question": "Which resume mentions Python and RAG?", "expected_sources": ["replace_with_resume_filename.txt"]}]
if __name__ == "__main__":
    for case in TEST_CASES:
        _, hits = ask(case["question"], mode="hybrid", top_k=5, threshold=0.0)
        sources = [h["metadata"]["source"] for h in hits]
        print(case["question"], "Recall@5:", recall_at_k(sources, case["expected_sources"]), "MRR:", reciprocal_rank(sources, case["expected_sources"]))
