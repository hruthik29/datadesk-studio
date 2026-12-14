import hashlib
import json
import threading
import time


class CacheService:
    """
    A simple in-memory cache service. Supports time-to-live (TTL) defaulting to 10 minutes.
    """
    def __init__(self, ttl_seconds=600):
        self.ttl_seconds = ttl_seconds
        self._values = {}
        self._lock = threading.Lock()
        self.index_version = 0

    def make_key(self, namespace, payload):
        serialized = json.dumps(payload, sort_keys=True, default=str)
        digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        return f"{namespace}:{self.index_version}:{digest}"

    def get(self, key):
        with self._lock:
            item = self._values.get(key)
            if not item:
                return None
            if item["expires_at"] < time.time():
                self._values.pop(key, None)
                return None
            return item["value"]

    def set(self, key, value, ttl=None):
        # Use custom TTL if provided, otherwise default to self.ttl_seconds
        effective_ttl = ttl if ttl is not None else self.ttl_seconds
        with self._lock:
            self._values[key] = {
                "value": value,
                "expires_at": time.time() + effective_ttl,
            }

    def invalidate_index(self):
        with self._lock:
            self.index_version += 1
            self._values.clear()

