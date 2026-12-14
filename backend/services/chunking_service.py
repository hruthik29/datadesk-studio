import hashlib
from dataclasses import dataclass


@dataclass
class TextChunk:
    id: str
    text: str
    metadata: dict


class ChunkingService:
    def __init__(self, chunk_size=1000, chunk_overlap=150):
        self.chunk_size = max(200, chunk_size)
        self.chunk_overlap = max(0, min(chunk_overlap, self.chunk_size // 2))

    def chunk_sections(self, sections, source_id):
        chunks = []
        for section_index, section in enumerate(sections):
            for chunk_index, text in enumerate(self._split_text(section.text)):
                digest = hashlib.sha256(
                    f"{source_id}:{section_index}:{chunk_index}:{text}".encode("utf-8")
                ).hexdigest()
                chunks.append(TextChunk(
                    id=digest,
                    text=text,
                    metadata={
                        **section.metadata,
                        "source_id": source_id,
                        "section_index": section_index,
                        "chunk_index": chunk_index,
                    },
                ))
        return chunks

    def _split_text(self, text):
        text = " ".join(str(text).split())
        if not text:
            return []
        chunks = []
        start = 0
        while start < len(text):
            end = min(len(text), start + self.chunk_size)
            if end < len(text):
                boundary = text.rfind(" ", start + self.chunk_size // 2, end)
                if boundary > start:
                    end = boundary
            chunks.append(text[start:end].strip())
            if end >= len(text):
                break
            start = max(start + 1, end - self.chunk_overlap)
        return chunks
