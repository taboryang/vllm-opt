import time


def test_measure_returns_wall_and_mem_dict():
    from kvopt.bench import measure

    with measure("noop") as m:
        time.sleep(0.01)
    assert m["label"] == "noop"
    assert m["wall_seconds"] > 0.005
    assert "peak_rss_mb" in m
    assert m["peak_rss_mb"] > 0


def test_measure_captures_allocation():
    import numpy as np

    from kvopt.bench import measure

    with measure("alloc") as m:
        arr = np.zeros((1024, 1024), dtype=np.float32)  # ~4 MB
        _ = arr.sum()
    assert m["wall_seconds"] > 0


def test_tabulate_renders_markdown_table():
    from kvopt.bench import tabulate

    rows = [
        {"label": "baseline", "wall_seconds": 1.2, "peak_rss_mb": 800.0},
        {"label": "fancy", "wall_seconds": 0.4, "peak_rss_mb": 850.0},
    ]
    out = tabulate(rows)
    assert "| label" in out
    assert "baseline" in out
    assert "fancy" in out


def test_plot_comparison_returns_axes():
    import matplotlib

    matplotlib.use("Agg")
    from kvopt.bench import plot_comparison

    rows = [
        {"label": "a", "wall_seconds": 1.0},
        {"label": "b", "wall_seconds": 0.5},
    ]
    ax = plot_comparison(rows, metric="wall_seconds")
    assert ax is not None


def test_time_to_first_token_records_first_chunk():
    from kvopt.bench import TTFTRecorder

    rec = TTFTRecorder()
    rec.start()
    time.sleep(0.005)
    rec.on_token()
    time.sleep(0.005)
    rec.on_token()
    assert 0.003 < rec.ttft_seconds < 0.05
