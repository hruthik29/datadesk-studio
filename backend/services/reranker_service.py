import threading
import math
from sentence_transformers import CrossEncoder
import torch
import os
import logging
logger = logging.getLogger(__name__)
class RerankerService:
    _model = None
    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", enabled=True, device=None):
        self.model_name = model_name
        if device is not None:
            self.device = device
        else:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
        logging.info(f"Initializing EmbeddingService with model '{self.model_name}' on device '{self.device}'")
        self.enabled = enabled
        try:
            # 1. Fast offline load from image cache
            self._model = CrossEncoder(
                self.model_name, 
                device=self.device, 
                local_files_only=True
            )
            logging.info(f"Loaded reranker '{self.model_name}' from local cache.")
        except Exception:
            # 2. Network fallback if not cached
            logging.warning(f"Reranker '{self.model_name}' not in local cache. Downloading...")
            self._model = CrossEncoder(
                self.model_name, 
                device=self.device, 
                local_files_only=False
            )
        self._lock = threading.Lock()

    def rerank(self, query, results, limit=5):
        if not results:
            return []
        if not self.enabled:
            return results[:limit]
        try:
            model = self._get_model()
            scores = model.predict([(query, item["text"]) for item in results])
            for item, score in zip(results, scores):
                raw_score = float(score)
                item["rerank_score"] = 1.0 / (1.0 + math.exp(-raw_score))
            return sorted(results, key=lambda item: item["rerank_score"], reverse=True)[:limit]
        except (RuntimeError, OSError):
            return results[:limit]

    def _get_model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        self.model_name = os.getenv("DATADESK_RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")                                                
                        logger.info(f"Loading reranking model: {self.model_name}...")
                        self._model = CrossEncoder(
                            self.model_name,
                            local_files_only=True,
                        )
                    except OSError:
                        self._model = CrossEncoder(self.model_name)
        return self._model
