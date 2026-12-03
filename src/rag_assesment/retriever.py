import pickle, re
from pathlib import Path
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from rag_assesment.chunking import fixed_chunking, structural_chunking, semantic_chunking
from rag_assesment.rrf import reciprocal_rank_fusion

def terms(text): return re.findall(r"[a-zA-Z0-9+#.]+", text.lower())

class Retriever:
    def __init__(self, model_name: str, store: Path):
        self.model = SentenceTransformer(model_name)
        self.store = Path(store)
        self.chunks, self.index, self.bm25 = [], None, None

    def build(self, docs: list[dict], strategy="fixed"):
        self.chunks = []
        for doc in docs:
            if strategy == "fixed": pieces = fixed_chunking(doc["text"])
            elif strategy == "structural": pieces = structural_chunking(doc["text"])
            elif strategy == "semantic": pieces = semantic_chunking(doc["text"], self.model)
            else: raise ValueError("chunking must be fixed, structural, or semantic")
            for n, piece in enumerate(pieces):
                self.chunks.append({"text": piece, "metadata": {**doc["metadata"], "chunk_id": n, "chunking": strategy}})
        if not self.chunks: raise ValueError("No chunks. Add files to data folders first.")
        vecs = self.model.encode([c["text"] for c in self.chunks], normalize_embeddings=True, show_progress_bar=True).astype("float32")
        self.index = faiss.IndexFlatIP(vecs.shape[1]); self.index.add(vecs)
        self.bm25 = BM25Okapi([terms(c["text"]) for c in self.chunks])
        self.store.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.store / "index.faiss"))
        with open(self.store / "chunks.pkl", "wb") as f: pickle.dump(self.chunks, f)
        with open(self.store / "bm25.pkl", "wb") as f: pickle.dump(self.bm25, f)
        return len(self.chunks)

    def load(self):
        self.index = faiss.read_index(str(self.store / "index.faiss"))
        with open(self.store / "chunks.pkl", "rb") as f: self.chunks = pickle.load(f)
        with open(self.store / "bm25.pkl", "rb") as f: self.bm25 = pickle.load(f)

    def search(self, query, mode="hybrid", top_k=5, threshold=0.25, document_type="all",
               source="", candidate="", job_title="", rrf_k=60):
        if self.index is None: self.load()
        count = len(self.chunks); fetch = min(max(top_k * 5, 20), count)
        q = self.model.encode([query], normalize_embeddings=True).astype("float32")
        ds, di = self.index.search(q, fetch)
        dense = [(int(i), float(s)) for s, i in zip(ds[0], di[0]) if i >= 0]
        kw_scores = self.bm25.get_scores(terms(query))
        kw_ids = np.argsort(kw_scores)[::-1][:fetch]
        keyword = [(int(i), float(kw_scores[i])) for i in kw_ids]
        dense_map = dict(dense)
        if mode == "dense":
            ranked = [i for i, s in dense if s >= threshold]
        elif mode == "keyword":
            ranked = [i for i, s in keyword]
        elif mode == "hybrid":
            ranked = [i for i, _ in reciprocal_rank_fusion([[i for i, _ in dense], [i for i, _ in keyword]], rrf_k)]
        else: raise ValueError("mode must be dense, keyword, or hybrid")
        filters = {"document_type": "" if document_type == "all" else document_type,
                   "source": source.strip().lower(), "candidate": candidate.strip().lower(),
                   "job_title": job_title.strip().lower()}
        results = []
        for i in ranked:
            item = self.chunks[i]; meta = item["metadata"]
            if any(v and str(meta.get(k, "")).lower() != v for k, v in filters.items()): continue
            score = dense_map.get(i, 0.0)
            if mode == "dense" and score < threshold:
                continue
            results.append({"text": item["text"], "metadata": meta, "score": score})
            if len(results) >= top_k: break
        return results
