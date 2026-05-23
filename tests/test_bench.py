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
