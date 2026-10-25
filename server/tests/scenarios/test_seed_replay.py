import pytest

pytestmark = pytest.mark.slow


def test_replay_recovers_80_percent(replay_report):
    print("\n" + replay_report.format())
    assert replay_report.matched / replay_report.expected >= 0.8
