import os
import subprocess
import sys

_SCRIPT = r"""
import gc, random, sys, time
import numpy as np
from PySide6.QtCore import QThreadPool, QTimer
from PySide6.QtWidgets import QApplication
from puzzle_joiner.worker import Worker

app = QApplication([])
delivered = [0]

def start():
    def task(progress):
        time.sleep(random.random() * 0.02)
        return np.zeros((600, 800, 4), np.uint8)
    w = Worker(task)
    w.signals.finished.connect(lambda result: delivered.__setitem__(0, delivered[0] + 1))
    w.signals.error.connect(lambda message: None)
    QThreadPool.globalInstance().start(w)

spawn = QTimer(); spawn.timeout.connect(start); spawn.start(1)
collect = QTimer(); collect.timeout.connect(gc.collect); collect.start(3)
QTimer.singleShot(int(sys.argv[1]), app.quit)
app.exec()
QThreadPool.globalInstance().waitForDone()
"""


def test_unreferenced_workers_deliver_without_crashing():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen", PYTHONPATH=root)
    proc = subprocess.run([sys.executable, "-c", _SCRIPT, "8000"],
                          env=env, cwd=root, capture_output=True, timeout=60)
    assert proc.returncode == 0, proc.stderr.decode()[-2000:]
