import hashlib
import threading
from sentence_transformers import SentenceTransformer  # Load eagerly on startup!
import logging
import torch
logger = logging.getLogger(__name__)
class EmbeddingService:
    def __init__(self, model_name=None):
        self.model_name = model_name or os.getenv("DATADESK_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        logger.info(f"Loading embedding model: {self.model_name}...")

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading embedding model '{self.model_name}' on device: {self.device}")

        # Pre-load the model ONCE when container starts
        self._model = SentenceTransformer(self.model_name, device=self.device, local_files_only=True)
        self._cache = {}
        self._lock = threading.Lock()

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        self.model_name = os.getenv("EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2")
                        logger.info(f"Loading embedding model: {self.model_name}...")
                        # Pre-load the model ONCE when container starts
                        self._model = SentenceTransformer(self.model_name)
                    except OSError:
                        self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_documents(self, texts):
        missing = []
        keys = []
        for text in texts:
            key = hashlib.sha256(text.encode("utf-8")).hexdigest()
            keys.append(key)
            if key not in self._cache:
                missing.append((key, text))
        if missing:
            vectors = self._get_model().encode(
                [text for _, text in missing],
                batch_size=32,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            for (key, _), vector in zip(missing, vectors):
                self._cache[key] = vector.tolist()
        return [self._cache[key] for key in keys]

    def embed_query(self, query):
        return self.embed_documents([query])[0]
