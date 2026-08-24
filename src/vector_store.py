from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np


class FAISSStore:
    def __init__(self, index_path: str | Path, metadata_path: str | Path):
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)
        self.index = None
        self.metadata: list[dict[str, Any]] = []

    @property
    def is_ready(self) -> bool:
        return (
            self.index is not None
            and self.index.ntotal > 0
            and len(self.metadata) == self.index.ntotal
        )

    def build(self, embeddings: np.ndarray, metadata: list[dict[str, Any]]):
        embeddings = np.asarray(embeddings, dtype="float32")
        if len(embeddings) == 0:
            raise ValueError("Cannot build an index with zero embeddings.")
        if len(embeddings) != len(metadata):
            raise ValueError("Embedding count and metadata count do not match.")

        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        self.metadata = metadata
        self.save()

    def add(self, embeddings: np.ndarray, metadata: list[dict[str, Any]]):
        embeddings = np.asarray(embeddings, dtype="float32")
        if len(embeddings) == 0:
            raise ValueError("Cannot add zero embeddings.")
        if len(embeddings) != len(metadata):
            raise ValueError("Embedding count and metadata count do not match.")

        if self.index is None:
            self.build(embeddings, metadata)
            return

        if embeddings.shape[1] != self.index.d:
            raise ValueError(
                f"Embedding dimension mismatch: index={self.index.d}, new={embeddings.shape[1]}"
            )

        self.index.add(embeddings)
        self.metadata.extend(metadata)
        self.save()

    def save(self):
        if self.index is None:
            raise ValueError("No FAISS index to save.")

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(self.index_path))
        self.metadata_path.write_text(
            json.dumps(self.metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def load(self) -> bool:
        self.index = None
        self.metadata = []

        if not self.index_path.exists() or not self.metadata_path.exists():
            return False

        try:
            index = faiss.read_index(str(self.index_path))
            metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))

            if not isinstance(metadata, list):
                raise ValueError("metadata.json is not a list.")

            if index.ntotal != len(metadata):
                raise ValueError(
                    f"Index/metadata mismatch: FAISS={index.ntotal}, metadata={len(metadata)}"
                )

            if index.ntotal == 0:
                return False

            self.index = index
            self.metadata = metadata
            return True

        except Exception:
            self.index = None
            self.metadata = []
            return False

    def search(self, query_embedding: np.ndarray, k: int = 8):
        if not self.is_ready:
            return []

        k = min(k, self.index.ntotal)
        vector = np.asarray(query_embedding, dtype="float32").reshape(1, -1)

        if vector.shape[1] != self.index.d:
            raise ValueError(
                f"Query dimension {vector.shape[1]} does not match index dimension {self.index.d}."
            )

        scores, ids = self.index.search(vector, k)
        results = []

        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue
            item = dict(self.metadata[int(idx)])
            item["score"] = float(score)
            item["vector_id"] = int(idx)
            results.append(item)

        return results

    def clear(self):
        self.index = None
        self.metadata = []

        for path in (self.index_path, self.metadata_path):
            try:
                if path.exists():
                    path.unlink()
            except OSError:
                pass
