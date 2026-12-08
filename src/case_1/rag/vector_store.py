import numpy as np


class VectorStore:
    def __init__(
        self, texts: list[str], metas: list[dict], embedder, min_score: float = 0.05
    ):
        self.embedder = embedder
        self.min_score = min_score
        self.texts = texts
        self.metas = metas
        if hasattr(embedder, "fit"):
            embedder.fit(texts)
        vectors = np.array(embedder.embed_documents(texts), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.matrix = vectors / norms

    def search(self, query: str, k: int):
        if len(self.texts) == 0:
            return []
        q = np.array(self.embedder.embed_query(query), dtype=np.float32)
        norm = float(np.linalg.norm(q))
        if norm > 0:
            q = q / norm
        scores = self.matrix @ q
        order = np.argsort(-scores)[:k]
        hits = []
        for idx in order:
            score = float(scores[idx])
            if score <= self.min_score:
                continue
            hits.append(
                {
                    "text": self.texts[idx],
                    "meta": self.metas[idx],
                    "score": score,
                }
            )
        return hits
