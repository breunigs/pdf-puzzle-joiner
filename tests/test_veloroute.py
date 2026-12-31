"""Running veloroute's import task on a finished georeferenced export."""

import io
import subprocess
import threading

import pytest

from puzzle_joiner import veloroute


@pytest.fixture
def repo(tmp_path):
    """A directory that looks enough like the veloroute checkout."""
    (tmp_path / "mix.exs").write_text("")
    return str(tmp_path)


class _Stdin:
    """Records what was piped to the task, surviving the close."""

    def __init__(self):
        self.written = ""
        self.closed = False

    def write(self, text):
        self.written += text

    def flush(self):
        pass

    def close(self):
        self.closed = True


class _Popen:
    """Stands in for the task's process, recording how it was started."""

    def __init__(self, returncode=0, lines=(), block=False):
        self._returncode = returncode
        self._lines = list(lines)
        self._block = block
        self.released = threading.Event()
        self.seen = None
        self.killed = False
        self.terminated = False
        self.returncode = None

    def __call__(self, args, **kwargs):
        self.seen = (args, kwargs)
        self.stdin = _Stdin()
        if self._block:
            self.stdout = self
        else:
            self.stdout = io.StringIO(
                "".join(line + "\n" for line in self._lines))
        return self

    # Only used in the blocking case: hold the read until the timer kills us.
    def __iter__(self):
        self.released.wait(5)
        return iter(self._lines)

    def close(self):
        pass

    def wait(self, timeout=None):
        self.returncode = self._returncode

    def kill(self):
        self.killed = True
        self.released.set()

    def terminate(self):
        self.terminated = True
        self.released.set()


class TestAvailable:
    def test_a_checkout_is_recognised(self, repo):
        assert veloroute.available(repo)

    def test_an_empty_directory_is_not(self, tmp_path):
        assert not veloroute.available(str(tmp_path))


class TestCommand:
    """The repo pins its own Elixir, OTP and Rust, and they are not ours."""

    def test_it_goes_through_mise(self):
        command = veloroute._command("/tmp/p.qgs", "a")
        assert command[:3] == [veloroute.MISE, "exec", "--"]
        assert command[3:] == ["mix", veloroute.TASK, "/tmp/p.qgs", "a"]

    def test_without_mise_it_calls_mix_directly(self, monkeypatch):
        monkeypatch.setattr(veloroute, "MISE", "/nowhere/mise")
        assert veloroute._command("/tmp/p.qgs", "a")[0] == "mix"


class TestRunImport:
    def _run(self, monkeypatch, repo, popen, **kwargs):
        monkeypatch.setattr(subprocess, "Popen", popen)
        return veloroute.run_import("/tmp/plan_warped.qgs", "an-article",
                                    repo_dir=repo, **kwargs)

    def test_it_runs_the_task_in_the_checkout(self, monkeypatch, repo):
        popen = _Popen(lines=["output written to x.pmtiles"])
        ok, output = self._run(monkeypatch, repo, popen)
        assert ok
        assert output == "output written to x.pmtiles"
        args, kwargs = popen.seen
        assert args[-4:] == ["mix", veloroute.TASK, "/tmp/plan_warped.qgs",
                             "an-article"]
        assert kwargs["cwd"] == repo

    def test_the_project_path_is_passed_through_verbatim(self, monkeypatch, repo):
        """The caller picks the `.qgs`; this must not substitute anything."""
        popen = _Popen()
        monkeypatch.setattr(subprocess, "Popen", popen)
        veloroute.run_import("/some/where/plan_warped.qgs", "a", repo_dir=repo)
        assert popen.seen[0][-2] == "/some/where/plan_warped.qgs"

    def test_the_output_is_streamed_line_by_line(self, monkeypatch, repo):
        popen = _Popen(lines=["Compiling 3 files", "", "written to x.pmtiles"])
        seen = []
        self._run(monkeypatch, repo, popen, on_line=seen.append)
        assert seen == ["Compiling 3 files", "written to x.pmtiles"], \
            "blank lines are not worth a progress update"

    def test_the_streamed_lines_are_also_collected(self, monkeypatch, repo):
        popen = _Popen(lines=["one", "two"])
        _ok, output = self._run(monkeypatch, repo, popen)
        assert output == "one\ntwo"

    def test_the_overwrite_prompt_is_declined_by_default(self, monkeypatch, repo):
        popen = _Popen()
        self._run(monkeypatch, repo, popen)
        assert popen.stdin.written == "n\n"
        assert popen.stdin.closed, "the task waits for the pipe to close"

    def test_the_overwrite_prompt_is_accepted_when_asked_for(self, monkeypatch, repo):
        popen = _Popen()
        self._run(monkeypatch, repo, popen, overwrite=True)
        assert popen.stdin.written == "y\n"

    def test_stdin_is_never_merely_closed(self, monkeypatch, repo):
        """The task reads EOF as yes, so a closed stdin would overwrite."""
        popen = _Popen()
        self._run(monkeypatch, repo, popen)
        assert popen.seen[1]["stdin"] is subprocess.PIPE

    def test_a_reported_failure_is_a_failure(self, monkeypatch, repo):
        """The task prints its own errors and still exits 0."""
        popen = _Popen(returncode=0,
                       lines=["failed to convert:", "no visible layers"])
        ok, output = self._run(monkeypatch, repo, popen)
        assert not ok
        assert "no visible layers" in output

    def test_a_nonzero_exit_is_a_failure(self, monkeypatch, repo):
        ok, _output = self._run(monkeypatch, repo, _Popen(returncode=1))
        assert not ok

    def test_a_missing_checkout_is_refused_before_running(self, monkeypatch,
                                                          tmp_path):
        started = []
        monkeypatch.setattr(subprocess, "Popen",
                            lambda *a, **k: started.append(a))
        ok, output = veloroute.run_import("/tmp/x.qgs", "a",
                                          repo_dir=str(tmp_path))
        assert not ok
        assert str(tmp_path) in output
        assert started == []

    def test_a_missing_mix_is_reported(self, monkeypatch, repo):
        def explode(*_args, **_kwargs):
            raise FileNotFoundError()
        monkeypatch.setattr(subprocess, "Popen", explode)
        ok, output = veloroute.run_import("/tmp/x.qgs", "a", repo_dir=repo)
        assert not ok
        assert "not installed" in output

    def test_a_timeout_kills_the_task_and_is_reported(self, monkeypatch, repo):
        popen = _Popen(block=True)
        ok, output = self._run(monkeypatch, repo, popen, timeout=120 / 1000)
        assert not ok
        assert popen.killed
        assert "did not finish" in output


class TestDevServerRunning:
    def test_an_unused_directory_reads_as_free(self, tmp_path):
        assert not veloroute.dev_server_running(str(tmp_path))

    def test_a_missing_proc_is_survived(self, monkeypatch, tmp_path):
        """Not Linux, or no /proc: the check must decline, not raise."""
        def explode(_path):
            raise OSError()
        monkeypatch.setattr("os.listdir", explode)
        assert not veloroute.dev_server_running(str(tmp_path))


class TestCancel:
    def _run(self, monkeypatch, repo, popen, **kwargs):
        return TestRunImport._run(self, monkeypatch, repo, popen, **kwargs)

    def test_a_cancel_stops_the_task_and_is_reported(self, monkeypatch, repo):
        popen = _Popen(block=True)
        cancel = threading.Event()
        threading.Timer(0.1, cancel.set).start()
        ok, output = self._run(monkeypatch, repo, popen, cancel=cancel)
        assert not ok
        # SIGTERM, not SIGKILL: the task traps it and stops its container.
        assert popen.terminated
        assert not popen.killed
        assert "cancelled" in output

    def test_an_unset_cancel_changes_nothing(self, monkeypatch, repo):
        popen = _Popen(lines=["output written to x.pmtiles"])
        ok, _output = self._run(monkeypatch, repo, popen,
                                cancel=threading.Event())
        assert ok
        assert not popen.terminated
