from pathlib import Path

import pytest


def test_runner_raises_clear_error_when_binary_missing(tmp_path):
    from kvopt.llamacpp import LlamaCppRunner

    fake_gguf = tmp_path / "x.gguf"
    fake_gguf.write_bytes(b"GGUF")
    runner = LlamaCppRunner(
        model_path=fake_gguf, llama_cli="/nonexistent/llama-completion"
    )
    with pytest.raises(FileNotFoundError) as exc:
        runner.run("hi", max_tokens=4)
    assert "llama-completion" in str(exc.value)
    assert "README" in str(exc.value)


def test_parse_stderr_extracts_prompt_eval_and_eval_times():
    from kvopt.llamacpp import _parse_stderr_timings

    sample = """
    llama_print_timings:        load time =     350.0 ms
    llama_print_timings:      sample time =       2.0 ms
    llama_print_timings: prompt eval time =     120.0 ms /    50 tokens
    llama_print_timings:        eval time =     900.0 ms /   100 runs
    llama_print_timings:       total time =    1300.0 ms
    """
    parsed = _parse_stderr_timings(sample)
    assert parsed["prompt_eval_ms"] == pytest.approx(120.0)
    assert parsed["prompt_eval_tokens"] == 50
    assert parsed["eval_ms"] == pytest.approx(900.0)
    assert parsed["eval_runs"] == 100


def test_run_result_has_expected_fields():
    from kvopt.llamacpp import RunResult

    r = RunResult(
        text="hello",
        wall_seconds=1.5,
        peak_rss_bytes=200_000_000,
        prompt_eval_ms=100.0,
        eval_ms=900.0,
        prompt_eval_tokens=20,
        eval_runs=50,
        stderr_raw="",
    )
    assert r.text == "hello"
    assert r.peak_rss_bytes == 200_000_000
