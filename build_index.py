import argparse
from rag_assesment.pipeline import build_index
p = argparse.ArgumentParser()
p.add_argument("--chunking", choices=["fixed", "structural", "semantic"], default="fixed")
args = p.parse_args()
print(f"Created index with {build_index(args.chunking)} chunks using {args.chunking} chunking.")
