import json
import os
from datetime import datetime, timezone

import faiss
import numpy as np
from openai import OpenAI


class SemanticMemory:
    """FAISS-backed vector store for domain knowledge retrieval."""

    def __init__(self, data_dir: str = "data/semantic", embed_model: str = "text-embedding-3-small"):
        self._dir = data_dir
        self._embed_model = embed_model
        self._client = OpenAI()
        os.makedirs(data_dir, exist_ok=True)
        self._index_path = os.path.join(data_dir, "index.faiss")
        self._docs_path = os.path.join(data_dir, "docs.json")
        self._docs: list[dict] = []
        self._index: faiss.Index | None = None
        self._load()

    def _load(self) -> None:
        if os.path.exists(self._docs_path):
            with open(self._docs_path) as f:
                self._docs = json.load(f)
        if os.path.exists(self._index_path) and self._docs:
            self._index = faiss.read_index(self._index_path)

    def _save(self) -> None:
        with open(self._docs_path, "w") as f:
            json.dump(self._docs, f, ensure_ascii=False, indent=2)
        if self._index is not None:
            faiss.write_index(self._index, self._index_path)

    def _embed(self, text: str) -> np.ndarray:
        resp = self._client.embeddings.create(input=text, model=self._embed_model)
        vec = np.array(resp.data[0].embedding, dtype="float32")
        return vec / np.linalg.norm(vec)

    def add(self, text: str, source: str = "user") -> None:
        vec = self._embed(text).reshape(1, -1)
        if self._index is None:
            self._index = faiss.IndexFlatIP(vec.shape[1])
        self._index.add(vec)
        self._docs.append({
            "id": len(self._docs),
            "text": text,
            "source": source,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })
        self._save()

    def query(self, text: str, k: int = 3) -> list[str]:
        if self._index is None or len(self._docs) == 0:
            return []
        vec = self._embed(text).reshape(1, -1)
        k = min(k, len(self._docs))
        _, indices = self._index.search(vec, k)
        return [self._docs[i]["text"] for i in indices[0] if i < len(self._docs)]
