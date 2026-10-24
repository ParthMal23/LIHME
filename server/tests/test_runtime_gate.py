import threading
import time

from lihme.runtime.gate import RuntimeGate


def test_foreground_preempts_background():
    gate = RuntimeGate()
    got_bg = threading.Event()
    log = []

    def bg():
        with gate.background() as ev:
            got_bg.set()
            while not ev.is_set():
                time.sleep(0.005)
            log.append("bg_preempted")
        log.append("bg_released")

    t = threading.Thread(target=bg)
    t.start()
    assert got_bg.wait(2)
    with gate.foreground():
        log.append("fg_entered")
    t.join(2)
    assert log == ["bg_preempted", "bg_released", "fg_entered"]


def test_foreground_fifo():
    gate = RuntimeGate()
    order = []
    started = []

    def fg(n):
        with gate.foreground():
            order.append(n)
            time.sleep(0.02)

    with gate.foreground():
        threads = []
        for n in range(3):
            t = threading.Thread(target=fg, args=(n,))
            t.start()
            threads.append(t)
            time.sleep(0.05)
    for t in threads:
        t.join(2)
    assert order == [0, 1, 2]
