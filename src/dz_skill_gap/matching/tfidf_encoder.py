import math
import re
from collections import Counter
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from dz_skill_gap.taxonomy.builder import fold_skill_key

_TOKEN_RE = re.compile(r"[a-z0-9_+#.]+(?:/[a-z0-9_+#.]+)?")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(fold_skill_key(text))


class TfidfEncoder:
    """Lightweight deterministic TF-IDF encoder implementing TextEncoder."""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._idf: NDArray[np.float32] = np.zeros(0, dtype=np.float32)

    def fit(self, texts: Sequence[str]) -> "TfidfEncoder":
        """Fit vocabulary and smooth IDF weights from reference role texts."""
        doc_freq: Counter[str] = Counter()
        for text in texts:
            doc_freq.update(set(_tokenize(text)))
        ordered = sorted(doc_freq.keys())
        self._vocab = {token: idx for idx, token in enumerate(ordered)}
        n_docs = len(texts)
        self._idf = np.asarray(
            [math.log((1.0 + n_docs) / (1.0 + doc_freq[tok])) + 1.0 for tok in ordered],
            dtype=np.float32,
        )
        return self

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        normalize: bool = True,
        is_query: bool = False,
    ) -> NDArray[np.float32]:
        """Encode input texts into a 2D TF-IDF float32 matrix."""
        del batch_size, is_query
        if not texts:
            return np.zeros((0, max(len(self._vocab), 1)), dtype=np.float32)
        if not self._vocab:
            self.fit(texts)
        matrix = np.zeros((len(texts), len(self._vocab)), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            counts = Counter(_tokenize(text))
            for token, cnt in counts.items():
                col_idx = self._vocab.get(token)
                if col_idx is not None:
                    matrix[row_idx, col_idx] = (1.0 + math.log(cnt)) * float(self._idf[col_idx])
        if normalize and matrix.size > 0:
            norms = np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), np.float32(1e-12))
            matrix = np.asarray(matrix / norms, dtype=np.float32)
        return matrix
