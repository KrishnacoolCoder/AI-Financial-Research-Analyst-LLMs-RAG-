import numpy as np
from src.vector_store import FAISSStore


def test_vector_retrieval(tmp_path):
    store = FAISSStore(tmp_path / "index.faiss", tmp_path / "metadata.json")
    embeddings = np.array([[1, 0], [0, 1]], dtype="float32")
    metadata = [
        {"chunk_id": "a", "text": "revenue", "company": "A", "page": 1},
        {"chunk_id": "b", "text": "risk", "company": "B", "page": 2},
    ]
    store.build(embeddings, metadata)
    result = store.search(np.array([1, 0], dtype="float32"), k=1)
    assert len(result) == 1
    assert result[0]["chunk_id"] == "a"


def test_empty_retrieval(tmp_path):
    store = FAISSStore(tmp_path / "index.faiss", tmp_path / "metadata.json")
    assert store.search(np.array([1, 0], dtype="float32"), k=1) == []
