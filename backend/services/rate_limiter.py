import threading
import time
from collections import defaultdict, deque


class RateLimiter:
    def __init__(self):
        self._requests = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, bucket, identity, limit, window_seconds=60):
        now = time.time()
        key = (bucket, identity)
        with self._lock:
            timestamps = self._requests[key]
            cutoff = now - window_seconds
            while timestamps and timestamps[0] < cutoff:
                timestamps.popleft()
            if len(timestamps) >= limit:
                return False
            timestamps.append(now)
            return True
