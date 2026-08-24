from __future__ import annotations

from functools import lru_cache
from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=2)
def get_embedding_model(model_name: str):
    return SentenceTransformer(model_name)


def embed_texts(texts: list[str], model_name: str, batch_size: int = 32):
    model = get_embedding_model(model_name)
    return model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )


def embed_query(query: str, model_name: str):
    model = get_embedding_model(model_name)
    return model.encode(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0]
