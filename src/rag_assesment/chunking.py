import re
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

def fixed_chunking(text: str, size: int = 900, overlap: int = 150) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    return splitter.split_text(text)

def structural_chunking(text: str, max_chars: int = 1400) -> list[str]:
    # Split at heading-like lines, then pack paragraphs up to max_chars.
    lines = text.splitlines()
    sections, current = [], []
    heading = re.compile(r"(?i)^\s*(#{1,6}\s+.+|[A-Z][A-Z0-9 /&()_-]{3,}|experience|education|skills|projects|summary|requirements)\s*:?.*$")
    for line in lines:
        if heading.match(line.strip()) and current:
            sections.append("\n".join(current).strip()); current = [line]
        else:
            current.append(line)
    if current: sections.append("\n".join(current).strip())
    output = []
    for section in sections:
        paras = [p.strip() for p in section.split("\n\n") if p.strip()]
        buf = ""
        for para in paras:
            if buf and len(buf) + len(para) + 2 > max_chars:
                output.append(buf); buf = para
            else:
                buf = (buf + "\n\n" + para).strip()
        if buf: output.append(buf)
    return output

def semantic_chunking(text: str, model, max_chars: int = 1400, percentile: float = 80) -> list[str]:
    # Embedding distance between adjacent sentences determines semantic boundaries.
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    if len(sentences) < 2: return sentences
    vectors = model.encode(sentences, normalize_embeddings=True)
    distances = 1 - np.sum(vectors[:-1] * vectors[1:], axis=1)
    boundary = float(np.percentile(distances, percentile))
    output, buf = [], sentences[0]
    for i, sent in enumerate(sentences[1:]):
        if distances[i] >= boundary or len(buf) + len(sent) + 1 > max_chars:
            output.append(buf); buf = sent
        else: buf += " " + sent
    if buf: output.append(buf)
    return output
