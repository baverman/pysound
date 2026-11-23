import numpy as np

from pysound import scope
from pysound.scope import TapBuffer


def test_tap_buffer_keeps_latest_samples():
    buffer = TapBuffer(5)

    buffer.write(np.array([1, 2, 3], dtype=np.float32))
    buffer.write(np.array([4, 5, 6], dtype=np.float32))

    assert buffer.values(5).tolist() == [2, 3, 4, 5, 6]
    assert buffer.values(3).tolist() == [4, 5, 6]


def test_triggered_values_start_at_rising_crossing():
    buffer = TapBuffer(20)

    buffer.write(np.array([-1, 1], dtype=np.float32))
    assert buffer.triggered_values(2) is None

    buffer.write(np.array([2], dtype=np.float32))

    assert buffer.trigger_level == 0
    trigger_sample, values = buffer.triggered_values(2)
    assert trigger_sample == 1
    assert values.tolist() == [1, 2]



def test_trigger_uses_newest_complete_capture():
    buffer = TapBuffer(30)
    cycle = np.array([-1, 1, -1, -1], dtype=np.float32)

    buffer.write(np.tile(cycle, 3))

    trigger_sample, values = buffer.triggered_values(6)
    assert trigger_sample == 5
    assert values.tolist() == [1, -1, -1, -1, 1, -1]

def test_frequency_uses_trigger_period():
    buffer = TapBuffer(20)
    cycle = np.array([-1, 1, -1, -1], dtype=np.float32)

    buffer.write(cycle)
    assert buffer.frequency(400) is None

    buffer.write(cycle)

    assert buffer.frequency(400) == 100


def test_tap_returns_input_and_resets_stale_history(monkeypatch):
    scope.TAPS.clear()
    now = 10.0
    monkeypatch.setattr(scope.time, 'monotonic', lambda: now)
    first = np.array([1, 2], dtype=np.float32)

    assert scope.tap('test', first) is first

    now += scope.STALE_SECONDS + 0.1
    second = np.array([3], dtype=np.float32)
    scope.tap('test', second)

    assert scope.TAPS['test'].values(10).tolist() == [3]
