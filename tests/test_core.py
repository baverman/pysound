import math

import numpy as np

from pysound import core

core.FREQ = 1000
core.BUFSIZE = 64


def test_pitch_conversions() -> None:
    assert core.mtop(12) == 0
    assert core.mtop(24) == 1
    assert math.isclose(core.ptof(0), 16.351597831287414)
    assert core.ptof(4.75) == 440

    pitches = core.ensure_buf(0)
    pitches[1] = 1
    assert np.allclose(core.ptof(pitches)[:2], [16.351597831287414, 32.70319566257483])


def test_env_adsr_hold():
    env = core.env_adsr(stop=2)
    result = list(env(0, 0, 0, 0, 10))
    assert result[:11] == ([1] * 10 + [0])


def test_reverb_cross_feedback() -> None:
    effect = core.reverb(0.01)
    signal = core.ensure_buf(0)
    signal[0] = 1

    result = effect(signal, 2, 0.5)

    assert result.shape == (2, core.BUFSIZE)
    assert np.allclose(result[0][:6], [0, 0, 1, 0, -0.353553, 0.353553])
    assert np.allclose(result[1][:6], [0, 0, 0, 1, 0, 0.353553])


def test_reverb_stays_finite_at_high_feedback() -> None:
    effect = core.reverb(0.01)
    signal = core.ensure_buf(0)
    signal[0] = 1

    for _ in range(2000):
        result = effect(signal, 2, 0.9)

    assert np.isfinite(result).all()
    assert float(np.abs(result).max()) < 10


def test_reverb_channels_stay_separate() -> None:
    effect = core.reverb(0.01)
    stereo = core.pass_buf(None, 2)
    stereo[1, 0] = 1

    result = effect(stereo, 2, 0.5).copy()

    assert result.shape == (2, core.BUFSIZE)
    assert np.allclose(result[0][:6], [0, 0, 0, 0, 0, 0.353553])
    assert np.allclose(result[1][:6], [0, 0, 0, 1, 0, 0])


def test_allpass() -> None:
    effect = core.allpass(0.01)
    signal = core.ensure_buf(0)
    signal[0] = 1

    result = effect(signal, 2, 0.5)

    assert result[:7].tolist() == [-0.5, 0, 0.75, 0, 0.375, 0, 0.1875]


class _Envelope:
    def __init__(self) -> None:
        self.triggers = 0
        self.stops: list[object] = []

    def trigger(self) -> None:
        self.triggers += 1

    def stop(self, wait_decay: object = None) -> None:
        self.stops.append(wait_decay)


def _mono() -> tuple[core.mono, _Envelope]:
    envelope = _Envelope()

    def synth(_control: object, params: core.Voice):
        params.env = envelope
        return lambda: None

    return core.mono(object(), synth), envelope


def test_mono_releasing_background_note_keeps_current_note() -> None:
    voice, envelope = _mono()
    voice.note_on(0, 48, 0.25)
    voice.note_on(0, 60, 0.75)

    voice.note_off(0, 48)

    assert voice.mnote == 60
    assert voice.params.mnote == 60
    assert voice.params.volume == 0.75
    assert voice.stack == []
    assert envelope.triggers == 2


def test_mono_releasing_current_note_restores_previous_note() -> None:
    voice, envelope = _mono()
    voice.note_on(0, 48, 0.25)
    voice.note_on(0, 60, 0.75)

    voice.note_off(0, 60)

    assert voice.mnote == 48
    assert voice.params.mnote == 48
    assert voice.params.pitch == core.mtop(48)
    assert voice.params.volume == 0.25
    assert envelope.triggers == 3
