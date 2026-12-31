from PySide6.QtCore import QObject, Signal, QRunnable, QTimer

from .priority import _set_process_low_priority, _restore_process_priority


_live = set()


def hold_until_done(runnable, done):
    """Keep `runnable` alive until `done` has reached the GUI thread.

    QThreadPool deletes a runnable as soon as `run` returns, and with it the
    signals object it owns, while the signals it emitted are still queued for
    the GUI thread. Delivering one then segfaults in shiboken. `done` is
    emitted last, so once it arrives every earlier signal has been delivered.
    """
    _live.add(runnable)
    done.connect(lambda: QTimer.singleShot(0, lambda: _live.discard(runnable)))


class WorkerSignals(QObject):
    progress = Signal(int, str)
    finished = Signal(object)
    error = Signal(str)
    done = Signal()


class Worker(QRunnable):
    def __init__(self, fn, *args, **kwargs):
        super().__init__()
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.signals = WorkerSignals()
        hold_until_done(self, self.signals.done)

    def run(self):
        _set_process_low_priority()
        try:
            result = self.fn(*self.args, **self.kwargs, progress=self.signals.progress)
            self.signals.finished.emit(result)
        except Exception as e:
            self.signals.error.emit(str(e))
        finally:
            _restore_process_priority()
            self.signals.done.emit()
