"""Gateway-level duplicate ingress protection."""

from types import SimpleNamespace

from gateway.config import Platform
from gateway.run import GatewayRunner


def _event(message_id: str, *, profile: str = "", internal: bool = False):
    return SimpleNamespace(
        message_id=message_id,
        internal=internal,
        source=SimpleNamespace(platform=Platform.DISCORD, profile=profile),
    )


def test_duplicate_platform_message_is_suppressed_across_dispatch_paths():
    runner = object.__new__(GatewayRunner)
    event = _event("1533363921430384650")

    assert runner._is_duplicate_inbound_message(event) is False
    assert runner._is_duplicate_inbound_message(event) is True


def test_message_ids_are_namespaced_by_profile():
    runner = object.__new__(GatewayRunner)

    assert runner._is_duplicate_inbound_message(_event("123", profile="main")) is False
    assert runner._is_duplicate_inbound_message(_event("123", profile="work")) is False


def test_internal_events_are_not_deduplicated():
    runner = object.__new__(GatewayRunner)
    event = _event("123", internal=True)

    assert runner._is_duplicate_inbound_message(event) is False
    assert runner._is_duplicate_inbound_message(event) is False
