import threading
import time
from collections import defaultdict, deque


class ConversationMemory:
    def __init__(self, history_length=8, ttl_seconds=3600):
        self.history_length = history_length
        self.ttl_seconds = ttl_seconds
        self._sessions = defaultdict(lambda: deque(maxlen=self.history_length))
        self._updated = {}
        self._lock = threading.Lock()

    def add(self, session_id, question, answer):
        with self._lock:
            self._expire()
            self._sessions[session_id].append({"question": question, "answer": answer})
            self._updated[session_id] = time.time()

    def history(self, session_id):
        with self._lock:
            self._expire()
            return list(self._sessions.get(session_id, []))

    def contextualize(self, session_id, question):
        history = self.history(session_id)
        if not history:
            return question
        recent = history[-2:]
        context = " ".join(
            f"Previous question: {item['question']} Previous answer: {item['answer'][:500]}"
            for item in recent
        )
        return f"{context} Current question: {question}"

    def _expire(self):
        cutoff = time.time() - self.ttl_seconds
        stale = [session_id for session_id, timestamp in self._updated.items() if timestamp < cutoff]
        for session_id in stale:
            self._sessions.pop(session_id, None)
            self._updated.pop(session_id, None)
