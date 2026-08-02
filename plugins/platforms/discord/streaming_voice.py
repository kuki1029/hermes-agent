"""Discord-specific state for a gateway streaming-TTS turn."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from gateway.platforms.base import StreamingTTSHandle

if TYPE_CHECKING:
    from .voice_mixer import StreamingMixerChild, VoiceMixer


@dataclass
class DiscordStreamingTTSHandle(StreamingTTSHandle):
    guild_id: int = 0
    mixer: VoiceMixer | None = None
    stream: StreamingMixerChild | None = None
