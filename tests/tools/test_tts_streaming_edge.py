from types import SimpleNamespace
from unittest.mock import patch

from tools.tts_streaming import EdgeStreamer


def test_edge_streamer_emits_discord_native_pcm(tmp_path):
    pcm = b"a" * (64 * 1024 + 7)

    async def fake_generate(text, output_path, config):
        assert text == "First sentence."
        assert config["provider"] == "edge"
        return output_path

    with (
        patch("tools.tts_tool._generate_edge_tts", fake_generate),
        patch("tools.tts_streaming.shutil.which", return_value="/usr/bin/ffmpeg"),
        patch(
            "tools.tts_streaming.subprocess.run",
            return_value=SimpleNamespace(returncode=0, stdout=pcm, stderr=b""),
        ) as run,
    ):
        chunks = list(EdgeStreamer({"provider": "edge"}, {}).stream("First sentence."))

    assert EdgeStreamer.sample_rate == 48000
    assert EdgeStreamer.channels == 2
    assert chunks == [pcm[: 64 * 1024], pcm[64 * 1024 :]]
    command = run.call_args.args[0]
    assert command[command.index("-ar") + 1] == "48000"
    assert command[command.index("-ac") + 1] == "2"
