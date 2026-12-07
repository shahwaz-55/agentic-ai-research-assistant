from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from app.config import settings

_model = None

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _model

def chunk_text(text: str, chunk_size: int = 180, overlap: int = 30) -> list[str]:
    words = text.split()
    chunks, start = [], 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(words):
            break
        start = end - overlap
    return chunks

def save_chunks(chunks: list[str]) -> None:
    if not chunks:
        return
    vectors = np.asarray(get_model().encode(chunks, normalize_embeddings=True), dtype="float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    folder = Path(settings.vector_dir)
    folder.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(folder / "documents.faiss"))
    (folder / "chunks.txt").write_text("\\n---CHUNK---\\n".join(chunks), encoding="utf-8")

def search_chunks(query: str, top_k: int = 4) -> list[str]:
    folder = Path(settings.vector_dir)
    index_path, chunks_path = folder / "documents.faiss", folder / "chunks.txt"
    if not index_path.exists() or not chunks_path.exists():
        return []
    chunks = chunks_path.read_text(encoding="utf-8").split("\\n---CHUNK---\\n")
    query_vector = np.asarray(get_model().encode([query], normalize_embeddings=True), dtype="float32")
    index = faiss.read_index(str(index_path))
    _, ids = index.search(query_vector, min(top_k, len(chunks)))
    return [chunks[i] for i in ids[0] if 0 <= i < len(chunks)]
