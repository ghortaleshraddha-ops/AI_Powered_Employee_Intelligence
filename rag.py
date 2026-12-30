"""Retrieve HR policy passages with Sentence Transformers."""
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from config import HR_DOCS


@lru_cache(maxsize=1)
def _index():
    chunks = [(path.name, part.strip())
              for path in sorted(HR_DOCS.glob("*.txt"))
              for part in path.read_text(encoding="utf-8").split("\n\n")
              if part.strip()]
    if not chunks:
        raise FileNotFoundError(f"Add .txt files to {HR_DOCS}")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    vectors = model.encode([text for _, text in chunks], normalize_embeddings=True)
    return model, chunks, vectors


def retrieve(question, k=3):
    model, chunks, vectors = _index()
    scores = vectors @ model.encode(question, normalize_embeddings=True)
    return [(*chunks[i], float(scores[i])) for i in scores.argsort()[::-1][:k]]


if __name__ == "__main__":
    for source, text, score in retrieve(input("HR question: ")):
        print(f"[{score:.2f}] {source}: {text}")
