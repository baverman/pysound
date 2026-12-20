import math

import numpy as np

from pysound import core
from pysound.keys import Scancode
from pysound.types import AnyBuf

core.FREQ = 1000
core.BUFSIZE = 64


def test_input_state_drives_keyboard_and_midi_players() -> None:
    class RecordingPlayer(core.Player):
        def note_on(self, channel: int, mnote: int, volume: float) -> None:
            events.append((channel, mnote, volume))

        def note_off(self, channel: int, mnote: int) -> None:
            events.append((channel, mnote, 0.0))

    events: list[tuple[int, int, float]] = []
    player = RecordingPlayer()
    state = core.InputState(keys=(Scancode.Z,))
    step = core.kbd_player()
    step(state, player)
    state.keys = ()
    step(state, player)
    state.midi_notes.extend([(1, (2, 60, 127)), (0, (2, 60, 0))])
    assert not core.InputState().midi_notes
    core.midi_player(state, player)
    assert not state.midi_notes
    assert events == [(0, 48, 1.0), (0, 48, 0.0), (2, 60, 1.0), (2, 60, 0.0)]


def test_pitch_conversions() -> None:
    assert core.mtop(12) == 0
    assert core.mtop(24) == 1
    assert math.isclose(core.ptof(0), 16.351597831287414)
    assert core.ptof(4.75) == 440

    pitches = core.ensure_buf(0)
    pitches[1] = 1
    assert np.allclose(core.ptof(pitches)[:2], [16.351597831287414, 32.70319566257483])


def test_line_starts_at_initial_value() -> None:
    ramp = core.line(last=0.25)

    assert np.all(ramp(0.25, 128) == 0.25)


def test_line_continues_ramp_across_blocks() -> None:
    ramp = core.line()

    first = ramp(1.0, 128).copy()
    second = ramp(1.0, 128).copy()

    assert np.allclose(first, np.arange(1, 65) / 128)
    assert np.allclose(second, np.arange(65, 129) / 128)



def test_line_keeps_duration_for_current_target() -> None:
    ramp = core.line()

    first = ramp(1.0, 128).copy()
    second = ramp(1.0, 64).copy()

    assert np.allclose(first, np.arange(1, 65) / 128)
    assert np.allclose(second, np.arange(65, 129) / 128)


def test_line_restarts_from_current_value_for_new_target() -> None:
    ramp = core.line()
    first = ramp(1.0, 128).copy()

    result = ramp(0.0, 64)

    assert np.isclose(result[0], first[-1] - first[-1] / 64)
    assert np.isclose(result[-1], 0.0)


def test_timeline_uses_initial_arguments() -> None:
    calls: list[int] = []
    gen = core.timeline(lambda value: calls.append(value), (1,))

    gen()

    assert calls == [1]


def test_timeline_delays_are_relative_and_block_quantized() -> None:
    calls: list[int] = []
    base = core.timeline(lambda value: calls.append(value), (1,))
    delayed = base.delay(100, (2,))
    gen = delayed.delay(50, (3,))

    assert delayed is not base
    assert gen is not delayed

    for _ in range(4):
        gen()
    base()

    assert calls == [1, 1, 2, 3, 1]


def test_timeline_drives_line() -> None:
    ramp = core.timeline(core.line(), (1.0, 64.0)).delay(128, (0.0, 64.0))

    first = ramp().copy()
    second = ramp().copy()
    third = ramp().copy()

    assert np.allclose(first, np.arange(1, 65) / 64)
    assert np.all(second == 1)
    assert np.allclose(third, np.arange(63, -1, -1) / 64)


def test_env_adsr_hold() -> None:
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
        self.active = False


class _Synth:
    def __init__(self) -> None:
        self.env = _Envelope()
        self.release_tail = False
        self.params: list[core.Params] = []

    def __call__(self, params: core.Params) -> AnyBuf:
        self.params.append(params)
        self.env.active = bool(params.gate) or self.release_tail
        return core.ensure_buf(1)


def test_synth_decorator_attaches_envelope() -> None:
    env = _Envelope()

    @core.synth(env)
    def process(_params: core.Params) -> AnyBuf:
        return core.ensure_buf(0)

    assert process.env is env


def test_env_adsr_uses_gate_and_trigger_inputs() -> None:
    env = core.env_adsr(stopped=True)

    env(0, 0, 0.5, 0, gate=0, trigger=0)
    assert not env.active

    env(0, 0, 0.5, 0, gate=1, trigger=0)
    assert env.active

    env(0, 0, 0.5, 0, gate=0, trigger=0)
    assert not env.active

    env(0, 0, 0.5, 0, gate=0, trigger=1)
    assert env.active

    env(0, 0, 0.5, 0, gate=0, trigger=0)
    assert not env.active


def test_env_adsr_retriggers_on_consecutive_trigger_blocks() -> None:
    env = core.env_adsr(stopped=True, rise_k=0)

    first = env(128, 0, 1, 0, gate=1, trigger=1).copy()
    second = env(128, 0, 1, 0, gate=1, trigger=1).copy()

    assert np.isclose(first[-1], 0.5)
    assert np.isclose(second[-1], 0.75)


def test_env_adsr_reads_only_first_control_sample() -> None:
    env = core.env_adsr(stopped=True)
    gate = core.ensure_buf(1)
    gate[0] = 0

    env(0, 0, 0.5, 0, gate=gate)

    assert not env.active


class _Instrument:
    def __init__(self) -> None:
        self.synths: list[_Synth] = []

    def create_voice(self) -> _Synth:
        synth = _Synth()
        self.synths.append(synth)
        return synth


def test_voices_releasing_displaced_note_keeps_current_note() -> None:
    synth = _Synth()
    player = core.voices(synth)
    player.note_on(0, 48, 0.25)
    player.note_on(0, 60, 0.75)
    player.note_off(0, 48)

    assert np.allclose(player()[:, -1], 0.75)
    assert synth.params[-1].pitch == core.mtop(60)

    player.note_off(0, 60)
    player()
    assert len(player) == 0


def test_voices_restore_pitch_and_smooth_velocity() -> None:
    synth = _Synth()
    player = core.voices(synth)
    player.note_on(0, 48, 0.25)
    player()
    player.note_on(0, 60, 0.75)
    player()
    player()
    assert [p.trigger for p in synth.params] == [0, 1, 0]
    player.note_off(0, 60)

    result = player()
    assert synth.params[-1] == core.Params(core.mtop(48), gate=1, trigger=1)
    assert 0.25 < result[0, 0] < 0.75
    assert np.allclose(result[:, -1], 0.25)


def test_unlimited_voices_reuse_held_notes_but_drop_finished_voices() -> None:
    instrument = _Instrument()
    player = core.voices(instrument.create_voice)
    player.note_on(0, 48, 0.25)
    player.note_on(0, 48, 0.75)
    player.note_on(0, 60, 0.5)

    result = player()
    assert len(player) == len(instrument.synths) == 2
    assert instrument.synths[0].params[-1].trigger == 1
    assert np.allclose(result[:, -1], 1.25)

    player.note_off(0, 48)
    player()
    assert len(player) == 1
    player.note_on(0, 48, 1.0)
    assert len(instrument.synths) == 3


def test_voices_steal_oldest_and_restore_last_displaced_note() -> None:
    instrument = _Instrument()
    player = core.voices(instrument, count=2)
    for note in (48, 50, 52, 54):
        player.note_on(0, note, 1.0)
        player()

    first, second = instrument.synths
    assert first.params[-1].pitch == core.mtop(52)
    assert second.params[-1] == core.Params(core.mtop(54), trigger=1)
    player.note_off(0, 52)
    player()
    assert first.params[-1] == core.Params(core.mtop(50), trigger=1)
    player.note_off(0, 54)
    player()
    assert second.params[-1] == core.Params(core.mtop(48), trigger=1)


def test_voices_reuse_idle_voice_before_creating_another() -> None:
    instrument = _Instrument()
    player = core.voices(instrument, count=2)
    player.note_on(0, 48, 0.25)
    player()
    player.note_off(0, 48)
    assert np.allclose(player()[:, -1], 0.25)
    assert len(player) == 0

    player.note_on(0, 60, 1.0)
    player()
    assert len(instrument.synths) == 1
    assert instrument.synths[0].params[-1] == core.Params(core.mtop(60))


def test_voices_hard_limit_includes_releasing_voices() -> None:
    instrument = _Instrument()
    player = core.voices(instrument, count=3)
    for note in (48, 50, 52):
        player.note_on(0, note, 1.0)
    player()
    held, released, reused = instrument.synths
    released.release_tail = True
    player.note_off(0, 52)
    player.note_off(0, 50)
    player.note_on(0, 54, 1.0)
    player()

    assert len(player) == 3
    assert held.params[-1] == core.Params(core.mtop(48))
    assert released.params[-1].gate == 0
    assert reused.params[-1] == core.Params(core.mtop(54), trigger=1)

    player.note_on(0, 56, 1.0)
    player()
    assert len(instrument.synths) == 3
    assert released.params[-1] == core.Params(core.mtop(56), trigger=0)
