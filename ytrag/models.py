"""The three data structures the whole pipeline moves around."""

import uuid
from dataclasses import dataclass

from ytrag.config import LINK_REWIND_SECONDS

# Fixed namespace so the same chunk_id always produces the same Qdrant point
# ID. Qdrant only accepts UUIDs or unsigned ints as point IDs, so the readable
# "videoid:735" chunk_id gets hashed into a UUID — deterministically, which is
# what makes re-ingesting an upsert instead of a duplicate.
_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")


def format_timestamp(seconds: int) -> str:
    """735 -> '12:15', 4335 -> '1:12:15'."""
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


@dataclass
class Video:
    video_id: str
    title: str
    duration: int = 0  # seconds

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.video_id}"


@dataclass
class Segment:
    """Raw Whisper output. One utterance, with its own start/end."""

    start: float
    end: float
    text: str

    @property
    def word_count(self) -> int:
        return len(self.text.split())


@dataclass
class Chunk:
    """What actually gets embedded. Several segments merged into a time window.

    Two kinds of chunk live in the same collection:
    - video: a time window of a YouTube lecture transcript.
    - pdf: a text window of one page of an uploaded notes PDF.
    The pdf fields have defaults so old video chunks (and old payloads
    without them) still load.
    """

    chunk_id: str  # f"{video_id}:{start_sec}" or f"pdf:{file_name}:{page_no}:{chunk_no}"
    video_id: str
    video_title: str
    start_sec: int
    end_sec: int
    text: str
    source_type: str = "video"  # "video" or "pdf"
    file_name: str = ""
    page_no: int = 0

    @property
    def point_id(self) -> str:
        return str(uuid.uuid5(_NAMESPACE, self.chunk_id))

    @property
    def link_sec(self) -> int:
        """Where the citation link should land — slightly before the chunk."""
        return max(0, self.start_sec - LINK_REWIND_SECONDS)

    @property
    def url(self) -> str:
        # PDFs have no video to link to — never return a YouTube URL for them.
        if self.source_type == "pdf":
            return ""
        return f"https://www.youtube.com/watch?v={self.video_id}&t={self.link_sec}s"

    @property
    def timestamp(self) -> str:
        # PDFs are cited by page, not by time.
        if self.source_type == "pdf":
            return f"p.{self.page_no}"
        return format_timestamp(self.link_sec)

    def to_payload(self) -> dict:
        """Qdrant payload. Flat, primitives only — no None, no nested dicts."""
        return {
            "chunk_id": self.chunk_id,
            "video_id": self.video_id,
            "video_title": self.video_title,
            "start_sec": self.start_sec,
            "end_sec": self.end_sec,
            "text": self.text,
            "source_type": self.source_type,
            "file_name": self.file_name,
            "page_no": self.page_no,
        }

    @classmethod
    def from_payload(cls, payload: dict) -> "Chunk":
        return cls(
            chunk_id=payload["chunk_id"],
            video_id=payload.get("video_id", ""),
            video_title=payload.get("video_title", ""),
            start_sec=int(payload.get("start_sec", 0)),
            end_sec=int(payload.get("end_sec", 0)),
            text=payload["text"],
            source_type=payload.get("source_type", "video"),
            file_name=payload.get("file_name", ""),
            page_no=int(payload.get("page_no", 0)),
        )
