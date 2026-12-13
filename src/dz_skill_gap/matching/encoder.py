import importlib.util
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

DEFAULT_ENCODER_MODEL = "BAAI/bge-m3"


def is_neural_encoder_available() -> bool:
    """Return True when optional torch and sentence-transformers packages are installed."""
    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("sentence_transformers") is not None
    )


class TextEncoder(Protocol):
    """Protocol for dense text embedding encoders."""

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        normalize: bool = True,
        is_query: bool = False,
    ) -> NDArray[np.float32]:
        """Encode input texts into a 2D float32 embedding matrix."""
        ...


def _apply_model_prefix(texts: Sequence[str], model_name: str, is_query: bool) -> list[str]:
    if "e5" not in model_name.lower():
        return list(texts)
    prefix = "query: " if is_query else "passage: "
    return [f"{prefix}{text}" for text in texts]


class SentenceTransformerEncoder:
    """Lazy-loading wrapper around SentenceTransformer for bilingual encoding."""

    def __init__(
        self,
        model_name: str = DEFAULT_ENCODER_MODEL,
        device: str | None = None,
        max_seq_length: int = 1024,
    ) -> None:
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Install the optional ML dependencies with `uv sync --extra ml` or "
                '`pip install -e ".[ml]"` before running neural encoding.'
            ) from exc
        self.model_name = model_name
        use_cuda = (device is None and torch.cuda.is_available()) or (
            device is not None and device.startswith("cuda")
        )
        model_kwargs: dict[str, object] = {"torch_dtype": torch.float16} if use_cuda else {}
        self._model = SentenceTransformer(model_name, device=device, model_kwargs=model_kwargs)
        self._model.max_seq_length = min(int(self._model.max_seq_length), max_seq_length)

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        normalize: bool = True,
        is_query: bool = False,
    ) -> NDArray[np.float32]:
        """Encode a batch of texts into float32 embeddings."""
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        prepared = _apply_model_prefix(texts, self.model_name, is_query=is_query)
        vectors = self._model.encode(
            prepared,
            batch_size=batch_size,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
            show_progress_bar=len(prepared) >= 64,
        )
        return np.asarray(vectors, dtype=np.float32)


def _l2_normalize_rows(matrix: NDArray[np.float32]) -> NDArray[np.float32]:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.maximum(norms, np.float32(1e-12))
    return np.asarray(matrix / safe_norms, dtype=np.float32)


def cosine_similarity_matrix(
    queries: NDArray[np.float32],
    docs: NDArray[np.float32],
) -> NDArray[np.float32]:
    """Compute pairwise cosine similarities between query and document embeddings."""
    if queries.size == 0 or docs.size == 0:
        return np.zeros((queries.shape[0], docs.shape[0]), dtype=np.float32)
    q_norm = _l2_normalize_rows(queries)
    d_norm = _l2_normalize_rows(docs)
    return np.asarray(q_norm @ d_norm.T, dtype=np.float32)
