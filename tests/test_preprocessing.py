import pytest
from puzzle_joiner.preprocessing import parse_page_range


class TestParsePageRange:
    def test_simple_range(self):
        assert parse_page_range("1-3") == [1, 2, 3]

    def test_comma_separated(self):
        assert parse_page_range("1,3,5") == [1, 3, 5]

    def test_mixed(self):
        assert parse_page_range("1-3,5,7-8") == [1, 2, 3, 5, 7, 8]

    def test_deduplication(self):
        assert parse_page_range("1-3,2-4") == [1, 2, 3, 4]

    def test_single_page(self):
        assert parse_page_range("5") == [5]

    def test_empty_string(self):
        assert parse_page_range("") is None

    def test_all(self):
        assert parse_page_range("all") is None
        assert parse_page_range("ALL") is None

    def test_whitespace(self):
        assert parse_page_range("  1 - 3 , 5 ") == [1, 2, 3, 5]

    def test_sorted_output(self):
        assert parse_page_range("5,1,3") == [1, 3, 5]


class _FakeExecutor:
    """Runs nothing until the test finishes a page; records submit times."""

    def __init__(self, clock):
        self.clock = clock
        self.starts = []
        self.futures = []

    def submit(self, fn, args):
        import concurrent.futures
        f = concurrent.futures.Future()
        f.args = args
        self.starts.append((self.clock.t, args))
        self.futures.append(f)
        return f


class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _run_render(available, in_use, finish_at, workers=4, n=3):
    """Drive render_pages with the clock advancing per poll; page i finishes at finish_at[i]."""
    import concurrent.futures
    from puzzle_joiner import preprocessing as pp

    clock = _Clock()
    ex = _FakeExecutor(clock)
    real_wait = concurrent.futures.wait

    def fake_wait(fs, timeout, return_when):
        clock.t += timeout
        for f in ex.futures:
            i = f.args
            if not f.done() and clock.t >= ex.starts[i][0] + finish_at[i]:
                f.set_result(((i,), 100))
        return real_wait(fs, timeout=0, return_when=return_when)

    pp.concurrent.futures.wait, saved = fake_wait, pp.concurrent.futures.wait
    results = []
    try:
        pp.render_pages(ex, list(range(n)), workers, results.append,
                        available=available, in_use=in_use, clock=clock)
    finally:
        pp.concurrent.futures.wait = saved
    return ex.starts, results


class TestRenderPages:
    def test_starts_are_spaced_by_gap(self):
        starts, results = _run_render(lambda: 1 << 40, lambda: 0, [100, 100, 100])
        times = [t for t, _ in starts]
        assert times[0] == 0
        assert all(b - a >= 5 for a, b in zip(times, times[1:]))
        assert sorted(results) == [(0,), (1,), (2,)]

    def test_fast_page_does_not_hold_next_for_the_gap(self):
        # Page 0 runs long; page 1 finishes in 1 s, so page 2 follows it straight away.
        starts, _ = _run_render(lambda: 1 << 40, lambda: 0, [100, 1, 100])
        times = [t for t, _ in starts]
        assert times[1] >= 5
        assert times[2] - times[1] < 2

    def test_waits_while_memory_short(self):
        # Each running page holds 10 GB, only 1 GB free: pages run one at a time.
        starts, _ = _run_render(lambda: 1 << 30, lambda: 10 << 30, [20, 20, 20])
        times = [t for t, _ in starts]
        assert times[1] >= 20 and times[2] >= times[1] + 20

    def test_respects_worker_limit(self):
        starts, _ = _run_render(lambda: 1 << 40, lambda: 0, [30, 30, 30], workers=1)
        times = [t for t, _ in starts]
        assert times[1] >= 30 and times[2] >= 60


def test_descendants_rss_counts_child():
    import subprocess
    import sys
    from puzzle_joiner.memory import descendants_rss
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)"])
    try:
        import time
        time.sleep(0.3)
        assert descendants_rss() > 1 << 20
    finally:
        p.kill()
        p.wait()
