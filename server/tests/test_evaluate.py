from fastapi.testclient import TestClient

from lihme.app import create_app
from lihme.evaluate import run_questions
from lihme.runtime.fake import FakeRuntime


class Echo(FakeRuntime):
    """Replies with the recalled-memory system message, so recall quality decides the score."""

    def stream_chat(self, messages, *, max_tokens, temperature, cancel=None):
        yield "\n".join(m.content for m in messages if m.role == "system")


def test_eval_counts_correct(seeded_settings):
    qs = [
        {"question": "Aarav grew up in Indore, his hometown", "expected_any": ["Indore"]},
        {"question": "Aarav grew up in Indore, his hometown", "expected_any": ["no such text"]},
    ]
    with TestClient(create_app(seeded_settings, Echo())) as c:
        report = run_questions(c, qs)
    assert (report.correct, report.total) == (1, 2)
    assert report.failures == ("Aarav grew up in Indore, his hometown",)
    assert 0 < report.recall_p50_ms <= report.recall_p95_ms
