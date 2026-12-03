import argparse
from rag_assesment.pipeline import ask
p = argparse.ArgumentParser()
p.add_argument("question")
p.add_argument("--mode", choices=["dense", "keyword", "hybrid"], default="hybrid")
p.add_argument("--top-k", type=int, default=5)
p.add_argument("--threshold", type=float, default=0.25)
p.add_argument("--document-type", choices=["all", "resume", "job_description"], default="all")
p.add_argument("--source", default="")
args = p.parse_args()
answer, docs = ask(args.question, mode=args.mode, top_k=args.top_k, threshold=args.threshold,
                   document_type=args.document_type, source=args.source)
print("\nANSWER\n", answer, "\n\nSOURCES")
for r in docs: print(f"\n{r['metadata']['source']} (cosine={r['score']:.3f})\n{r['text'][:500]}")
