from types import SimpleNamespace

import numpy as np

from pysound import core, modules
from pysound.modules import EventSlice


def test_event_slice():
    es = EventSlice([(0, 'boo'), (2, 'foo')])
    assert list(es.iter_until(-1)) == []
    assert list(es.iter_until(0)) == ['boo']
    assert list(es.iter_until(0)) == []
    assert list(es.iter_until(1)) == []
    assert list(es.iter_until(3)) == ['foo']
    assert list(es.iter_until(4)) == []


def test_reverb_uses_right_channel() -> None:
    process = modules.reverb(SimpleNamespace(reverb=1.0, decay=0.9))
    buf = core.pass_buf(None, 2)
    buf[1, 0] = 1
    process(buf)
    peaks = []
    for _ in range(core.sps(0.15) // core.BUFSIZE + 1):
        buf.fill(0)
        peaks.append(np.max(np.abs(process(buf))))
    assert max(peaks) > 0


def test_volume_reads_control_each_block() -> None:
    ctl = SimpleNamespace(volume=0.5)
    process = modules.volume(ctl)
    buf = core.pass_buf(None, 2)
    buf.fill(1)
    np.testing.assert_array_equal(process(buf), 0.5)
    ctl.volume = 0.0
    np.testing.assert_array_equal(process(buf), 0)
