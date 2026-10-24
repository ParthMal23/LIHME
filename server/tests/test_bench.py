from lihme.bench import append_row, run_bench
from lihme.runtime.fake import FakeRuntime


def test_run_bench_and_append(tmp_path, settings):
    rt = FakeRuntime(chat_replies=[" ".join(["w"] * 20)], token_delay=0.001)
    res = run_bench(rt, prompt_tokens=50, gen_tokens=10)
    assert res.prefill_tps > 0 and res.gen_tps > 0 and res.ttft_s > 0
    out = tmp_path / "perf.md"
    append_row(out, res, runtime="fake", model=rt.model_id, n_threads=settings.n_threads,
               prompt_tokens=50)
    append_row(out, res, runtime="fake", model=rt.model_id, n_threads=settings.n_threads,
               prompt_tokens=50)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert sum(l.startswith("| date") for l in lines) == 1
    assert sum(l.startswith("| 20") for l in lines) == 2
    assert "i7-1165G7" in out.read_text(encoding="utf-8")
