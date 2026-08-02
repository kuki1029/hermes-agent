"""Tests for the Discord/OpenAI Realtime audio bridge."""

import base64
import json
from unittest.mock import MagicMock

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

    session._handle_event({"type": "input_audio_buffer.speech_started"})

    on_interrupt.assert_called_once_with()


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
        {"type": "response.create"},
    ]
