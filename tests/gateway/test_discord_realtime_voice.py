"""Tests for the Discord/OpenAI Realtime audio bridge."""

import base64
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

np = pytest.importorskip("numpy")

from plugins.platforms.discord.realtime_voice import (  # noqa: E402
    DiscordRealtimeVoiceSession,
    discord_pcm_to_realtime,
    realtime_pcm_to_discord,
)


def _session(**overrides):
    options = {
        "api_key": "test-key",
        "model": "gpt-realtime-2.1-mini",
        "voice": "marin",
        "instructions": "Be concise.",
        "eagerness": "auto",
        "on_audio": MagicMock(),
        "on_response_done": MagicMock(),
        "on_interrupt": MagicMock(),
        "on_tool": MagicMock(return_value="Hermes result"),
        "on_error": MagicMock(),
    }
    options.update(overrides)
    return DiscordRealtimeVoiceSession(**options)


def test_discord_pcm_converts_to_24khz_mono():
    left = np.arange(960, dtype=np.int16)
    right = left + 100
    discord_pcm = np.column_stack((left, right)).astype("<i2").tobytes()

    converted = np.frombuffer(discord_pcm_to_realtime(discord_pcm), dtype="<i2")

    assert len(converted) == 480
    np.testing.assert_array_equal(converted, ((left + right) // 2)[::2])


def test_realtime_pcm_converts_to_48khz_stereo():
    source = np.arange(480, dtype=np.int16)

    converted = np.frombuffer(
        realtime_pcm_to_discord(source.tobytes()), dtype="<i2"
    ).reshape(-1, 2)

    assert converted.shape == (960, 2)
    np.testing.assert_array_equal(converted[:, 0], np.repeat(source, 2))
    np.testing.assert_array_equal(converted[:, 1], np.repeat(source, 2))


def test_session_config_enables_semantic_vad_and_hermes_tool():
    config = _session()._session_config()

    assert config["type"] == "realtime"
    assert config["audio"]["input"]["format"] == {
        "type": "audio/pcm",
        "rate": 24000,
    }
    assert config["audio"]["input"]["turn_detection"] == {
        "type": "semantic_vad",
        "eagerness": "auto",
        "create_response": True,
        "interrupt_response": True,
    }
    assert config["tools"][0]["name"] == "hermes"


def test_audio_delta_streams_converted_pcm():
    on_audio = MagicMock()
    session = _session(on_audio=on_audio)
    source = np.arange(480, dtype=np.int16).tobytes()

    session._handle_event(
        {
            "type": "response.output_audio.delta",
            "delta": base64.b64encode(source).decode("ascii"),
        }
    )

    output = on_audio.call_args.args[0]
    assert len(output) == 3840


def test_speech_start_interrupts_current_playback():
    on_interrupt = MagicMock()
    session = _session(on_interrupt=on_interrupt)
    websocket = MagicMock()
    session._ws = websocket
    session._handle_event(
        {"type": "response.created", "response": {"id": "response-1"}}
    )

    session._handle_event({"type": "input_audio_buffer.speech_started"})

    on_interrupt.assert_called_once_with()
    assert json.loads(websocket.send.call_args.args[0]) == {
        "type": "response.cancel",
        "response_id": "response-1",
    }


def test_late_audio_is_dropped_after_interruption_until_next_response():
    on_audio = MagicMock()
    session = _session(on_audio=on_audio)
    session._ws = MagicMock()
    encoded = base64.b64encode(np.arange(480, dtype=np.int16).tobytes()).decode(
        "ascii"
    )
    audio_event = {"type": "response.output_audio.delta", "delta": encoded}

    session._handle_event(
        {"type": "response.created", "response": {"id": "response-1"}}
    )
    session._handle_event(audio_event)
    session._handle_event({"type": "input_audio_buffer.speech_started"})
    session._handle_event(audio_event)
    assert on_audio.call_count == 1

    session._handle_event(
        {"type": "response.created", "response": {"id": "response-2"}}
    )
    session._handle_event(audio_event)
    assert on_audio.call_count == 2


def test_cancelled_response_audio_stays_dropped_after_next_response_starts():
    on_audio = MagicMock()
    on_response_done = MagicMock()
    session = _session(
        on_audio=on_audio,
        on_response_done=on_response_done,
    )
    session._ws = MagicMock()
    encoded = base64.b64encode(np.arange(480, dtype=np.int16).tobytes()).decode(
        "ascii"
    )

    session._handle_event(
        {"type": "response.created", "response": {"id": "response-1"}}
    )
    session._handle_event({"type": "input_audio_buffer.speech_started"})
    session._handle_event(
        {"type": "response.created", "response": {"id": "response-2"}}
    )
    session._handle_event(
        {
            "type": "response.output_audio.delta",
            "response_id": "response-1",
            "delta": encoded,
        }
    )
    session._handle_event(
        {
            "type": "response.done",
            "response": {"id": "response-1", "status": "cancelled"},
        }
    )

    on_audio.assert_not_called()
    on_response_done.assert_not_called()
    assert session._active_response_id == "response-2"

    session._handle_event(
        {
            "type": "response.output_audio.delta",
            "response_id": "response-2",
            "delta": encoded,
        }
    )
    assert on_audio.call_count == 1


def test_cancel_race_error_does_not_close_realtime_session():
    session = _session()
    session._ws = MagicMock()
    session._drop_response_audio = True

    session._handle_event(
        {
            "type": "error",
            "error": {"message": "Cancellation failed: no active response found"},
        }
    )


def test_response_done_finishes_stream():
    on_response_done = MagicMock()
    session = _session(on_response_done=on_response_done)

    session._handle_event({"type": "response.done"})

    on_response_done.assert_called_once_with()


def test_hermes_tool_result_is_returned_to_realtime():
    on_tool = MagicMock(return_value="Found it in memory.")
    session = _session(on_tool=on_tool)
    websocket = MagicMock()
    session._ws = websocket

    session._run_tool("call-1", 290210024666562561, "Why did I choose Redis?")

    on_tool.assert_called_once_with(
        290210024666562561, "Why did I choose Redis?"
    )
    payloads = [json.loads(call.args[0]) for call in websocket.send.call_args_list]
    assert payloads == [
        {
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": "call-1",
                "output": "Found it in memory.",
            },
        },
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
        },
    ]


def test_duplicate_hermes_tool_request_is_resolved_without_second_response():
    session = _session()
    websocket = MagicMock()
    session._ws = websocket
    item = {
        "type": "function_call",
        "name": "hermes",
        "call_id": "call-1",
        "arguments": json.dumps({"request": "Check my Gmail"}),
    }

    with patch("plugins.platforms.discord.realtime_voice.threading.Thread") as thread:
        session._maybe_run_tool(item)
        session._maybe_run_tool({**item, "call_id": "call-2"})

    thread.assert_called_once()
    payloads = [json.loads(call.args[0]) for call in websocket.send.call_args_list]
    assert payloads == [
        {
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": "call-2",
                "output": "Duplicate request already handled.",
            },
        }
    ]


@pytest.mark.asyncio
async def test_realtime_hermes_tool_marks_turn_as_text_silent():
    from gateway.config import Platform
    from gateway.run import GatewayRunner

    adapter = MagicMock()
    adapter._voice_text_channels = {762112677236703322: 1531921152090570883}
    adapter._voice_sources = {}
    runner = object.__new__(GatewayRunner)
    runner.adapters = {Platform.DISCORD: adapter}
    runner._is_user_authorized = MagicMock(return_value=True)
    runner._handle_message = AsyncMock(return_value="Hermes result")

    result = await runner._handle_realtime_voice_tool(
        762112677236703322,
        290210024666562561,
        "What do you remember?",
    )

    event = runner._handle_message.await_args.args[0]
    assert result == "Hermes result"
    assert event.raw_message.realtime_voice_tool is True
