"""Data models for the UltraSinger GUI."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field


@dataclass
class LLMProvider:
    """An LLM API provider configuration.

    API keys are stored in the system keyring under
    ``llm_api_key_{id}`` — never in this dataclass or config.json.
    """

    name: str = ""  # display name, e.g. "Groq Free"
    api_base_url: str = ""  # e.g. "https://api.groq.com/openai/v1"
    default_model: str = ""  # e.g. "qwen/qwen3-32b"
    is_default: bool = False
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    def to_dict(self) -> dict:
        """Serialize for JSON config (no API key!)."""
        return {
            "id": self.id,
            "name": self.name,
            "api_base_url": self.api_base_url,
            "default_model": self.default_model,
            "is_default": self.is_default,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "LLMProvider":
        """Deserialize from JSON config (values of a wrong type, e.g. hand-edited, become text)."""
        def text(key: str) -> str:
            value = data.get(key)
            return value if isinstance(value, str) else ("" if value is None else str(value))

        return cls(
            id=text("id") or uuid.uuid4().hex[:8],
            name=text("name"),
            api_base_url=text("api_base_url"),
            default_model=text("default_model"),
            is_default=data.get("is_default") is True,
        )


@dataclass
class QueueItem:
    """A single item in the conversion queue."""

    input_source: str  # URL or file path
    input_type: str  # "url" or "file"
    title: str  # display title (from browser or filename)
    status: str = "pending"  # pending | running | done | failed | cancelled
    settings_overrides: dict = field(default_factory=dict)
    # The imported file it is from had more settings for it, which an import does not take
    settings_left_out: bool = False
    resolved_config: dict = field(default_factory=dict)  # filled at run time
    video_id: str = ""  # Video ID (for interceptor lookup)
    exit_code: int | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    result_info: dict = field(default_factory=dict)
    # result_info keys (populated during/after conversion):
    #   language: str          — detected language code (e.g. "en", "de")
    #   lyrics_source: str     — "synced" | "plain" | "other version" | "transcribed"
    #   pipeline: str          — "reference" | "plain" | "remote" | "whisper"
    #   whisper_fallback: bool — True if reference pipeline failed
    #   output_folder: str     — path to the song output folder
