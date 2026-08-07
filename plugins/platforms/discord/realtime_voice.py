"""Bidirectional OpenAI Realtime audio bridge for Discord voice channels."""

from __future__ import annotations

import base64
import json
import logging
import queue
import threading
import time
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

REALTIME_URL = "wss://api.openai.com/v1/realtime"
_AUDIO_QUEUE_FRAMES = 100


def discord_pcm_to_realtime(pcm: bytes) -> bytes:
    """Convert Discord 48 kHz stereo s16le PCM to Realtime 24 kHz mono."""
    import numpy as np

    samples = np.frombuffer(pcm, dtype="<i2")
    complete = len(samples) - (len(samples) % 2)
    if complete <= 0:
        return b""
    stereo = samples[:complete].reshape(-1, 2).astype(np.int32)
    mono = ((stereo[:, 0] + stereo[:, 1]) // 2).astype("<i2")
    return mono[::2].tobytes()


def realtime_pcm_to_discord(pcm: bytes) -> bytes:
    """Convert Realtime 24 kHz mono s16le PCM to Discord 48 kHz stereo."""
    import numpy as np

    samples = np.frombuffer(pcm[: len(pcm) - (len(pcm) % 2)], dtype="<i2")
    if not len(samples):
        return b""
    upsampled = np.repeat(samples, 2)
    return np.repeat(upsampled[:, None], 2, axis=1).astype("<i2").tobytes()


def _require_websocket_connect():
    try:
        from websockets.sync.client import connect
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError("websockets is required for Discord Realtime voice") from exc
    return connect


class DiscordRealtimeVoiceSession:
    """Threaded full-duplex Realtime session with server-side turn detection."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        voice: str,
        instructions: str,
        eagerness: str,
        on_audio: Callable[[bytes], None],
        on_response_done: Callable[[], None],
        on_interrupt: Callable[[], None],
        on_tool: Optional[Callable[[int, str], str]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._voice = voice
        self._instructions = instructions
        self._eagerness = eagerness
        self._on_audio = on_audio
        self._on_response_done = on_response_done
        self._on_interrupt = on_interrupt
        self._on_tool = on_tool
        self._on_error = on_error
        self._ws: Any = None
        self._send_lock = threading.Lock()
        self._stop = threading.Event()
        self._audio_queue: queue.Queue[bytes] = queue.Queue(
            maxsize=_AUDIO_QUEUE_FRAMES
        )
        self._sender: Optional[threading.Thread] = None
        self._receiver: Optional[threading.Thread] = None
        self._last_user_id = 0
        self._tool_calls: set[str] = set()
        self._active_response_id = ""
        self._drop_response_audio = False
        self._interrupted_response_ids: set[str] = set()
        self._recent_tool_requests: dict[tuple[int, str], float] = {}

    @property
    def active(self) -> bool:
        return self._ws is not None and not self._stop.is_set()

    def start(self, timeout: float = 15.0) -> None:
        connect = _require_websocket_connect()
        headers = [("Authorization", f"Bearer {self._api_key}")]
        url = f"{REALTIME_URL}?model={self._model}"
        try:
            self._ws = connect(url, additional_headers=headers, open_timeout=timeout)
        except TypeError:
            self._ws = connect(url, extra_headers=headers, open_timeout=timeout)

        self._send_json({"type": "session.update", "session": self._session_config()})
        self._wait_until_configured(timeout)
        self._sender = threading.Thread(
            target=self._send_audio_loop,
            daemon=True,
            name="discord-realtime-audio-send",
        )
        self._receiver = threading.Thread(
            target=self._receive_loop,
            daemon=True,
            name="discord-realtime-events",
        )
        self._sender.start()
        self._receiver.start()

    def close(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
        self._ws = None
        current = threading.current_thread()
        for worker in (self._sender, self._receiver):
            if worker is not None and worker is not current:
                worker.join(timeout=1.0)

    def push_discord_pcm(self, user_id: int, pcm: bytes) -> bool:
        if not self.active:
            return False
        converted = discord_pcm_to_realtime(pcm)
        if not converted:
            return False
        self._last_user_id = user_id
        try:
            self._audio_queue.put_nowait(converted)
        except queue.Full:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._audio_queue.put_nowait(converted)
            except queue.Full:
                return False
        return True

    def _session_config(self) -> dict[str, Any]:
        tools = []
        if self._on_tool is not None:
            tools.append(
                {
                    "type": "function",
                    "name": "hermes",
                    "description": (
                        "Use Hermes for personal memory, prior decisions, connected "
                        "services, current information, coding, calculations, research, "
                        "or any action. Pass the user's complete request."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "request": {
                                "type": "string",
                                "description": "The complete request for Hermes.",
                            }
                        },
                        "required": ["request"],
                        "additionalProperties": False,
                    },
                }
            )
        return {
            "type": "realtime",
            "output_modalities": ["audio"],
            "instructions": self._instructions,
            "tools": tools,
            "tool_choice": "auto",
            "max_output_tokens": 1024,
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "noise_reduction": {"type": "near_field"},
                    "turn_detection": {
                        "type": "semantic_vad",
                        "eagerness": self._eagerness,
                        "create_response": True,
                        "interrupt_response": True,
                    },
                },
                "output": {
                    "format": {"type": "audio/pcm", "rate": 24000},
                    "voice": self._voice,
                    "speed": 1.0,
                },
            },
        }

    def _wait_until_configured(self, timeout: float) -> None:
        while True:
            raw = self._ws.recv(timeout=timeout)
            event = self._parse_event(raw)
            event_type = event.get("type")
            if event_type == "session.updated":
                return
            if event_type == "error":
                raise RuntimeError(self._error_text(event))

    def _send_audio_loop(self) -> None:
        while not self._stop.is_set():
            try:
                pcm = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._send_json(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(pcm).decode("ascii"),
                    }
                )
            except Exception as exc:
                self._fail(exc)
                return

    def _receive_loop(self) -> None:
        try:
            while not self._stop.is_set():
                raw = self._ws.recv()
                if raw is None:
                    raise RuntimeError("Realtime connection closed")
                self._handle_event(self._parse_event(raw))
        except Exception as exc:
            if not self._stop.is_set():
                self._fail(exc)

    def _handle_event(self, event: dict[str, Any]) -> None:
        event_type = event.get("type")
        if event_type == "response.created":
            response = event.get("response") or {}
            self._active_response_id = str(response.get("id") or "")
            self._drop_response_audio = (
                self._active_response_id in self._interrupted_response_ids
            )
            logger.info(
                "Discord Realtime response started: %s",
                self._active_response_id or "unknown",
            )
            return
        if event_type in {"response.output_audio.delta", "response.audio.delta"}:
            response_id = str(event.get("response_id") or "")
            if (
                self._drop_response_audio
                or response_id in self._interrupted_response_ids
                or (
                    response_id
                    and self._active_response_id
                    and response_id != self._active_response_id
                )
            ):
                return
            encoded = event.get("delta") or ""
            if encoded:
                pcm = realtime_pcm_to_discord(base64.b64decode(encoded))
                if pcm:
                    self._on_audio(pcm)
            return
        if event_type == "input_audio_buffer.speech_started":
            self._drop_response_audio = True
            interrupted_response_id = self._active_response_id
            if interrupted_response_id:
                self._interrupted_response_ids.add(interrupted_response_id)
            logger.warning(
                "Discord Realtime speech started; interrupting response: %s",
                interrupted_response_id or "none",
            )
            self._on_interrupt()
            if interrupted_response_id:
                self._send_json(
                    {
                        "type": "response.cancel",
                        "response_id": interrupted_response_id,
                    }
                )
            return
        if event_type in {"response.done", "response.completed", "response.cancelled"}:
            response = event.get("response") or {}
            response_id = str(response.get("id") or event.get("response_id") or "")
            response_status = str(response.get("status") or "unknown")
            logger.info(
                "Discord Realtime response finished: id=%s status=%s active=%s",
                response_id or "unknown",
                response_status,
                self._active_response_id or "none",
            )
            if not response_id or response_id == self._active_response_id:
                self._active_response_id = ""
                self._drop_response_audio = False
                self._on_response_done()
            if response_id:
                self._interrupted_response_ids.discard(response_id)
            return
        if event_type == "response.output_item.done":
            self._maybe_run_tool(event.get("item") or {})
            return
        if event_type == "error":
            if self._is_cancel_race_error(event):
                return
            raise RuntimeError(self._error_text(event))

    def _maybe_run_tool(self, item: dict[str, Any]) -> None:
        if item.get("type") != "function_call" or item.get("name") != "hermes":
            return
        call_id = str(item.get("call_id") or "")
        if not call_id or call_id in self._tool_calls or self._on_tool is None:
            return
        self._tool_calls.add(call_id)
        try:
            arguments = json.loads(item.get("arguments") or "{}")
        except (TypeError, ValueError):
            arguments = {}
        request = str(arguments.get("request") or "").strip()
        if request and self._is_duplicate_tool_request(self._last_user_id, request):
            logger.warning(
                "Suppressing duplicate Discord Realtime tool request: user=%s",
                self._last_user_id,
            )
            self._send_json(
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": "Duplicate request already handled.",
                    },
                }
            )
            return
        threading.Thread(
            target=self._run_tool,
            args=(call_id, self._last_user_id, request),
            daemon=True,
            name=f"discord-realtime-tool-{call_id[:8]}",
        ).start()

    def _is_duplicate_tool_request(self, user_id: int, request: str) -> bool:
        normalized = " ".join(request.lower().split())
        if not normalized:
            return False
        now = time.monotonic()
        cutoff = now - 30.0
        self._recent_tool_requests = {
            key: seen_at
            for key, seen_at in self._recent_tool_requests.items()
            if seen_at >= cutoff
        }
        key = (user_id, normalized)
        if key in self._recent_tool_requests:
            return True
        self._recent_tool_requests[key] = now
        return False

    def _run_tool(self, call_id: str, user_id: int, request: str) -> None:
        try:
            output = self._on_tool(user_id, request) if request else "No request provided."
        except Exception as exc:
            output = f"Hermes failed: {exc}"
        try:
            self._send_json(
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": str(output)[:12000],
                    },
                }
            )
            self._send_json(
                {
                    "type": "response.create",
                    "response": {
                        "instructions": (
                            "Speak the Hermes tool result to the user now. Preserve "
                            "the requested names and details, and speak naturally."
                        ),
                        "tools": [],
                        "output_modalities": ["audio"],
                    },
                }
            )
        except Exception as exc:
            self._fail(exc)

    def _send_json(self, payload: dict[str, Any]) -> None:
        if self._ws is None:
            raise RuntimeError("Realtime session is not connected")
        with self._send_lock:
            self._ws.send(json.dumps(payload))

    @staticmethod
    def _parse_event(raw: Any) -> dict[str, Any]:
        try:
            parsed = json.loads(raw) if isinstance(raw, (str, bytes, bytearray)) else raw
        except (TypeError, ValueError):
            return {}
        return parsed if isinstance(parsed, dict) else {}

    @staticmethod
    def _error_text(event: dict[str, Any]) -> str:
        error = event.get("error") or event
        if isinstance(error, dict):
            return str(error.get("message") or error.get("code") or error)
        return str(error)

    def _is_cancel_race_error(self, event: dict[str, Any]) -> bool:
        message = self._error_text(event).lower()
        return "cancel" in message and any(
            phrase in message
            for phrase in ("no active response", "not active", "not found")
        )

    def _fail(self, exc: Exception) -> None:
        message = str(exc)
        logger.warning("Discord Realtime voice failed: %s", message)
        self.close()
        if self._on_error is not None:
            try:
                self._on_error(message)
            except Exception:
                pass
