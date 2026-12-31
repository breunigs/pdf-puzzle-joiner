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


def _write_pdf(path, page_w, page_h, image, content):
    """A one-page PDF drawing `image` (RGB uint8) as /Im0 with `content`."""
    import zlib
    h, w = image.shape[:2]
    data = zlib.compress(image.tobytes())
    content = content.encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_w} {page_h}] "
         f"/Resources << /XObject << /Im0 5 0 R >> >> /Contents 4 0 R >>").encode(),
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        (f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} "
         f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode "
         f"/Length {len(data)} >>\nstream\n").encode() + data + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    with open(path, "wb") as f:
        f.write(out)


def _test_image():
    """300x200 RGB with no symmetry, so every orientation looks different."""
    import numpy as np
    y, x = np.mgrid[0:200, 0:300]
    img = np.stack([x * 255 // 300, y * 255 // 200, np.full_like(x, 90)], -1).astype(np.uint8)
    img[20:80, 30:120] = (200, 30, 30)
    img[130:180, 220:280] = (20, 20, 160)
    return img


needs_poppler = pytest.mark.skipif(
    __import__("shutil").which("pdftocairo") is None, reason="poppler not installed")


@needs_poppler
class TestExtractPageImage:
    def test_full_page_image_comes_out_native(self, tmp_path):
        import cv2
        from puzzle_joiner.preprocessing import extract_page_image
        img = _test_image()
        pdf = str(tmp_path / "page.pdf")
        _write_pdf(pdf, 216, 144, img, "q 216 0 0 144 0 0 cm /Im0 Do Q")
        out = extract_page_image(pdf)
        assert out is not None and out.shape == (200, 300, 3)
        assert (abs(out.astype(int) - cv2.cvtColor(img, cv2.COLOR_RGB2BGR)) <= 1).all()

    def test_rotated_placement_is_undone(self, tmp_path):
        import cv2
        import numpy as np
        from puzzle_joiner.preprocessing import extract_page_image
        img = _test_image()
        pdf = str(tmp_path / "page.pdf")
        _write_pdf(pdf, 144, 216, img, "q 0 216 -144 0 144 0 cm /Im0 Do Q")
        out = extract_page_image(pdf)
        assert out is not None and out.shape == (300, 200, 3)
        expected = np.rot90(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), 1)
        assert (abs(out.astype(int) - expected) <= 1).all()

    def test_vector_overlay_renders_instead(self, tmp_path):
        from puzzle_joiner.preprocessing import extract_page_image
        pdf = str(tmp_path / "page.pdf")
        _write_pdf(pdf, 216, 144, _test_image(),
                   "q 216 0 0 144 0 0 cm /Im0 Do Q 0 g 20 20 80 60 re f")
        assert extract_page_image(pdf) is None

    def test_small_image_renders_instead(self, tmp_path):
        from puzzle_joiner.preprocessing import extract_page_image
        pdf = str(tmp_path / "page.pdf")
        _write_pdf(pdf, 600, 400, _test_image(), "q 216 0 0 144 0 0 cm /Im0 Do Q")
        assert extract_page_image(pdf) is None
