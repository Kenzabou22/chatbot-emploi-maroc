"""Embeddings locaux (sentence-transformers). Aucun coût, tourne sur CPU."""
import config


class Embedder:
    def __init__(self, model_name: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name or config.EMBEDDING_MODEL
        self.model = SentenceTransformer(self.model_name)
        # Les modèles E5 demandent un préfixe "passage:" / "query:"
        self.use_e5_prefix = "e5" in self.model_name.lower()

    def embed_passages(self, texts: list[str], show_progress: bool = True) -> list[list[float]]:
        prefix = "passage: " if self.use_e5_prefix else ""
        vectors = self.model.encode(
            [prefix + t for t in texts],
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        prefix = "query: " if self.use_e5_prefix else ""
        vector = self.model.encode([prefix + text], normalize_embeddings=True)
        return vector[0].tolist()
