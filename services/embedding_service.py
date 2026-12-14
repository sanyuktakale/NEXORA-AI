"""Local Sentence Transformers embedding generation service (Cycle 8)."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any, Final

from utils.helpers import get_logger

LOGGER = get_logger("nexora.services.embedding")

DEFAULT_EMBEDDING_MODEL: Final[str] = "all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIMENSION: Final[int] = 384


class EmbeddingError(Exception):
    """Base error raised by the embedding generation layer."""


class EmbeddingValidationError(EmbeddingError):
    """Raised when input texts or parameters for embedding are invalid."""


class EmbeddingModelError(EmbeddingError):
    """Raised when the Sentence Transformer model cannot be loaded or executed."""


class EmbeddingService:
    """Generates dense vector embeddings cleanly outside Streamlit UI code."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        model: Any | None = None,
        *,
        normalize_embeddings: bool = True,
        local_files_only: bool | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise EmbeddingValidationError("Embedding model name must be a non-empty string.")
        self._model_name = model_name.strip()
        self._model = model
        self._normalize_embeddings = normalize_embeddings
        self._local_files_only = local_files_only

    @property
    def model_name(self) -> str:
        """Return the configured Sentence Transformer model identifier."""
        return self._model_name

    @property
    def is_loaded(self) -> bool:
        """Return True once the underlying embedding model has been loaded."""
        return self._model is not None

    def _load_model(self) -> Any:
        """Lazily load the Sentence Transformer model with local-cache-first fallback."""
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingModelError(
                "sentence-transformers is not installed. Run "
                "`python -m pip install -r requirements.txt` and restart."
            ) from exc

        try:
            if self._local_files_only is True:
                self._model = SentenceTransformer(
                    self._model_name,
                    local_files_only=True,
                )
            elif self._local_files_only is False:
                self._model = SentenceTransformer(self._model_name)
            else:
                try:
                    # Prefer local Hugging Face cache first so offline restarts stay fast.
                    self._model = SentenceTransformer(
                        self._model_name,
                        local_files_only=True,
                    )
                except (OSError, ValueError, RuntimeError):
                    self._model = SentenceTransformer(self._model_name)
        except Exception as exc:
            LOGGER.warning(
                "Failed to load embedding model '%s' (%s).",
                self._model_name,
                type(exc).__name__,
            )
            raise EmbeddingModelError(
                f"Unable to load embedding model '{self._model_name}'. "
                "Verify internet access for first-time download or ensure the model "
                "weights are present in the local Hugging Face cache."
            ) from exc

        LOGGER.info("Loaded embedding model '%s'.", self._model_name)
        return self._model

    def get_embedding_dimension(self) -> int:
        """Return the vector dimension produced by the configured model."""
        model = self._load_model()
        for attr in ("get_embedding_dimension", "get_sentence_embedding_dimension"):
            getter = getattr(model, attr, None)
            if callable(getter):
                dim = getter()
                if isinstance(dim, int) and dim > 0:
                    return dim
        sample = self.embed_text("dimension check")
        return len(sample)

    @staticmethod
    def _validate_texts(texts: Sequence[str]) -> list[str]:
        if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
            raise EmbeddingValidationError("texts must be a sequence of non-empty strings.")
        if not texts:
            raise EmbeddingValidationError("At least one non-empty text is required for embedding.")

        cleaned: list[str] = []
        for idx, item in enumerate(texts):
            if not isinstance(item, str) or not item.strip():
                raise EmbeddingValidationError(
                    f"Input text at position {idx} is empty or invalid."
                )
            cleaned.append(item.strip())
        return cleaned

    @staticmethod
    def _coerce_vectors(raw_output: Any, expected_count: int) -> list[list[float]]:
        if raw_output is None:
            raise EmbeddingModelError("Embedding model returned empty output.")

        rows = raw_output.tolist() if hasattr(raw_output, "tolist") else list(raw_output)
        if len(rows) != expected_count:
            raise EmbeddingModelError(
                f"Expected {expected_count} embedding vector(s), got {len(rows)}."
            )

        vectors: list[list[float]] = []
        expected_dim: int | None = None
        for row in rows:
            vec = [float(value) for value in row]
            if not vec:
                raise EmbeddingModelError("Embedding model returned an empty vector.")
            if not all(math.isfinite(value) for value in vec):
                raise EmbeddingModelError("Embedding vector contains non-finite values.")
            if expected_dim is None:
                expected_dim = len(vec)
            elif len(vec) != expected_dim:
                raise EmbeddingModelError(
                    "Embedding vectors have inconsistent dimensions within a batch."
                )
            vectors.append(vec)
        return vectors

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 32,
    ) -> list[list[float]]:
        """Generate validated dense embeddings for a sequence of texts."""
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise EmbeddingValidationError("batch_size must be a positive integer.")

        cleaned_texts = self._validate_texts(texts)
        model = self._load_model()

        try:
            raw_embeddings = model.encode(
                cleaned_texts,
                batch_size=batch_size,
                normalize_embeddings=self._normalize_embeddings,
                show_progress_bar=False,
            )
        except EmbeddingError:
            raise
        except Exception as exc:
            LOGGER.warning(
                "Embedding generation failed for model '%s' (%s).",
                self._model_name,
                type(exc).__name__,
            )
            raise EmbeddingModelError(
                f"Failed to generate embeddings with model '{self._model_name}'."
            ) from exc

        vectors = self._coerce_vectors(raw_embeddings, expected_count=len(cleaned_texts))
        LOGGER.info(
            "Generated %d embedding vector(s) using '%s' (dim=%d).",
            len(vectors),
            self._model_name,
            len(vectors[0]),
        )
        return vectors

    def embed_text(self, text: str) -> list[float]:
        """Generate a single validated embedding vector for `text`."""
        if not isinstance(text, str) or not text.strip():
            raise EmbeddingValidationError("Input text cannot be empty or whitespace-only.")
        return self.embed_texts([text])[0]
