import math
import random
import time
import wave
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import partial
from typing import Any, ParamSpec, Protocol, TypeVar, cast, overload

from . import cfilters
from . import numpy as np
from .cfilters import addr
from .types import AnyBuf, AnyStream, AudioBuf, SampleBuf, SampleStream

# FREQ = 44100
FREQ = 48000
BUFSIZE = 512
MAX_CHANNELS = 2

tau = np.pi * 2

P = ParamSpec('P')
R = TypeVar('R')
BufT = TypeVar('BufT', bound=AnyBuf)


class MasterVolume(Protocol):
    """State carrying the output gain."""

    master_volume: float


class Tempo(Protocol):
    """State carrying the tempo in beats per minute."""

    tempo: float


@dataclass
class Params:
    """Control signals supplied to a synth for one audio block."""

    pitch: float | SampleBuf
    gate: float | SampleBuf = 1.0
    trigger: float | SampleBuf = 0.0


class Envelope(Protocol):
    active: bool


class Synth(Protocol):
    @property
    def env(self) -> Envelope: ...

    def __call__(self, params: Params) -> AnyBuf: ...


class Instrument(Protocol):
    def create_voice(self) -> Synth: ...


type VoiceSource = Synth | Instrument | Callable[[], Synth]


def synth(env: Envelope) -> Callable[[Callable[[Params], AnyBuf]], Synth]:
    """Attach the authoritative envelope to a synth processor."""

    def decorate(process: Callable[[Params], AnyBuf]) -> Synth:
        process.env = env  # type: ignore[attr-defined]
        return process  # type: ignore[return-value]

    return decorate


class ADSREnvelope(Envelope, Protocol):
    last: float

    def __call__(
        self,
        attack: float,
        decay: float,
        sustain: float,
        release: float,
        hold: float = 0.0,
        gate: float | SampleBuf | None = None,
        trigger: float | SampleBuf | None = None,
    ) -> SampleBuf: ...

    def stop(self, wait_decay: bool | None = None) -> None: ...

    def trigger(self) -> None: ...


class AHREnvelope(Envelope, Protocol):
    last: float

    def __call__(self, attack: float, hold: float, release: float) -> SampleBuf: ...

    def stop(self, wait_decay: bool | None = None) -> None: ...

    def trigger(self) -> None: ...


def choicer[T](values: Iterable[T]) -> Iterator[T]:
    values = list(values)
    last = None
    while True:
        random.shuffle(values)
        if values[0] == last:
            values[0], values[1] = values[1], values[0]
        yield from values
        last = values[-1]


def mtof(num: float) -> float:
    return 440 * 2 ** ((num - 69) / 12)


@overload
def mtop(num: float) -> float: ...


@overload
def mtop(num: SampleBuf) -> SampleBuf: ...


def mtop(num: float | SampleBuf) -> float | SampleBuf:
    return (num - 12) / 12


@overload
def ptof(pitch: float) -> float: ...


@overload
def ptof(pitch: SampleBuf) -> SampleBuf: ...


def ptof(pitch: float | SampleBuf) -> float | SampleBuf:
    return 440 * 2 ** (pitch - 4.75)


def sinsum(steps: int, partials: Iterable[float]) -> tuple[SampleBuf, SampleBuf]:
    x = np.linspace(0, 1, steps, endpoint=False, dtype=np.float32)
    y = np.zeros(steps, dtype=np.float32)
    for p, v in enumerate(partials, 1):
        y = y + v * np.sin(x * tau * p)
    y /= np.max(y)
    return x, y


sin_partials: list[float] = [1.0]


def saw_partials(n: int) -> list[float]:
    return [1 / i for i in range(1, n + 1)]


def tri_partials(n: int) -> list[float]:
    return [((-1) ** ((i - 1) // 2)) * 1 / i**2 if i % 2 else 0.0 for i in range(1, n + 1)]


def square_partials(n: int) -> list[float]:
    return [1 / i if i % 2 else 0.0 for i in range(1, n + 1)]


sin_t = sinsum(2048, sin_partials)


def phasor_apply(sig: SampleBuf, table: tuple[SampleBuf, SampleBuf]) -> SampleBuf:
    return np.interp(sig, *table).astype(np.float32)


class phasor:
    def __init__(self, phase: float = 0.0, srate: int = FREQ) -> None:
        self.phase = phase
        self.srate = srate
        self.fdelta = ensure_buf(0)
        self.sig = ensure_buf(0)

    def __call__(self, freq: float | SampleBuf) -> SampleBuf:
        f = self.fdelta
        if type(freq) in (int, float, np.float64):
            f[:] = freq / self.srate
        else:
            np.divide(freq, self.srate, out=f)

        self.phase = cfilters.lib.phasor(addr(self.sig), addr(f), len(f), self.phase)
        return self.sig


def shold(value: float = 0.0, prev: float = 0.0) -> Callable[[SampleBuf, SampleBuf], SampleBuf]:
    def process(sig: SampleBuf, phase: SampleBuf) -> SampleBuf:
        nonlocal value, prev
        result = cfilters.shold(sig, phase, value, prev)
        value = result[-1]
        prev = phase[-1]
        return result

    return process


class osc:
    def __init__(
        self,
        table: tuple[SampleBuf, SampleBuf],
        phase: float = 0.0,
        freq: int = FREQ,
        p: phasor | None = None,
    ) -> None:
        self.phasor = p or phasor(phase, freq)
        self.table = table

    def __call__(self, freq: float | SampleBuf) -> SampleBuf:
        return np.interp(self.phasor(freq), *self.table).astype(np.float32)

    def reset(self, phase: float = 0.0) -> None:
        self.phasor.phase = phase


@overload
def ensure_buf(
    value: float | np.float32 | np.float64 | SampleBuf,
    dtype: type[np.float32] = np.float32,
    size: int | None = None,
    out: SampleBuf | None = None,
) -> SampleBuf: ...


@overload
def ensure_buf(
    value: float | np.ndarray[tuple[int], np.dtype[np.int32]],
    dtype: type[np.int32],
    size: int | None = None,
    out: np.ndarray[tuple[int], np.dtype[np.int32]] | None = None,
) -> np.ndarray[tuple[int], np.dtype[np.int32]]: ...


def ensure_buf(
    value: Any, dtype: Any = np.float32, size: int | None = None, out: Any = None
) -> Any:
    if type(value) in (int, float, np.float64, np.float32):
        if out is not None:
            out[:] = value
            return out
        return np.full(size or BUFSIZE, value, dtype=dtype)
    return value


def as_audio(buf: AnyBuf) -> AudioBuf:
    if buf.ndim == 1:
        return buf.reshape(1, -1)  # type: ignore[return-value]
    return buf  # type: ignore[return-value]


@overload
def pass_buf(buf: SampleBuf | None, channels: None = None) -> SampleBuf: ...


@overload
def pass_buf(buf: AudioBuf | None, channels: int) -> AudioBuf: ...


def pass_buf(buf: SampleBuf | AudioBuf | None, channels: int | None = None) -> Any:
    if buf is None:
        if channels is None:
            buf = np.full(BUFSIZE, 0, dtype=np.float32)
        else:
            buf = np.full((channels, BUFSIZE), 0, dtype=np.float32)
    return buf


def square() -> Callable[[float | SampleBuf, float | SampleBuf], SampleBuf]:
    o = phasor()

    def sig(f: float | SampleBuf, duty: float | SampleBuf) -> SampleBuf:
        return (o(f) > ensure_buf(duty)).astype(np.float32) * 2.0 - 1.0  # type: ignore[return-value]

    return sig


def noise() -> SampleBuf:
    return np.random.rand(BUFSIZE).astype(np.float32) * 2.0 - 1.0  # type: ignore[return-value]


def seed_noise(seed: int | None = None) -> Callable[[], SampleBuf]:
    state = np.random.RandomState(seed)

    def process() -> SampleBuf:
        return state.rand(BUFSIZE).astype(np.float32) * 2.0 - 1.0  # type: ignore[return-value]

    return process


def seed_noise2(seed: int | None = None) -> Callable[[], SampleBuf]:
    state = np.random.RandomState(seed)

    def process() -> SampleBuf:
        return (state.rand(BUFSIZE).astype(np.float32) > 0.5) * 2.0 - 1.0  # type: ignore[return-value]

    return process


def line(last: float = 0.0) -> Callable[[float, float], SampleBuf]:
    target = last
    elapsed = 0
    cnt = 0
    e = np.empty(BUFSIZE, dtype=np.float32)
    offsets = np.arange(1, BUFSIZE + 1, dtype=np.float32)

    def pgen(value: float, duration: float) -> SampleBuf:
        nonlocal last, target, elapsed, cnt
        if value != target:
            target = value
            elapsed = 0
            cnt = sps(duration / 1000)

        left = cnt - elapsed
        if left <= 0:
            last = target
            e.fill(target)
        else:
            samples = min(BUFSIZE, left)
            add = (target - last) / left
            e[:samples] = last + offsets[:samples] * add
            last += samples * add

            if samples == left:
                last = target
                e[samples:] = target

        elapsed += BUFSIZE
        return e

    return pgen


class timeline[R, *Args]:
    """Call a block generator with arguments that change on a relative timeline.

    Delayed changes are applied at block boundaries. Each delay is measured from
    the preceding change, not from the start of the timeline.
    """

    def __init__(self, fn: Callable[[*Args], R], initial_args: tuple[*Args]) -> None:
        self.fn = fn
        self.initial_args = initial_args
        self.args = initial_args
        self.events: list[tuple[int, tuple[*Args]]] = []
        self.event_pos = 0
        self.elapsed = 0

    def delay(self, duration: float, args: tuple[*Args]) -> 'timeline[R, *Args]':
        at = (self.events[-1][0] if self.events else 0) + sps(duration / 1000)
        result = timeline(self.fn, self.initial_args)
        result.events = [*self.events, (at, args)]
        return result

    def __call__(self) -> R:
        while self.event_pos < len(self.events):
            at, args = self.events[self.event_pos]
            if at > self.elapsed:
                break
            self.args = args
            self.event_pos += 1

        result = self.fn(*self.args)
        self.elapsed += BUFSIZE
        return result


def ensure_gen(
    thing: Iterator[BufT] | Callable[[], BufT | None],
) -> Callable[[], BufT | None]:
    if hasattr(thing, '__iter__'):
        iterator = cast(Iterator[BufT], thing)

        def gen() -> BufT | None:
            return next(iterator, None)

        return gen
    return thing


class menv:
    def __init__(self, *envs: Any) -> None:
        self._envs = envs

    def stop(self, wait_decay: bool | None = None) -> None:
        for e in self._envs:
            e.stop(wait_decay)

    @property
    def active(self) -> bool:
        return any(it.active for it in self._envs)


class _Voice:
    def __init__(self, synth: Synth) -> None:
        self.synth = synth
        self.pitch = 0.0
        self.volume = 0.0
        self.vol_line = line()
        self.gate = False
        self.trigger = False
        self.previous_gate = False

    def assign(self, mnote: int, volume: float) -> None:
        self.pitch = mtop(mnote)
        self.volume = volume
        # A release between blocks may not have reached the synth yet.
        self.trigger = self.gate or self.previous_gate
        self.gate = True

    def render(self) -> AnyBuf:
        data = self.synth(Params(self.pitch, float(self.gate), float(self.trigger)))
        self.previous_gate = self.gate
        self.trigger = False
        return data * self.vol_line(self.volume, 10)


class voices:
    """Allocate one persistent synth or up to count factory voices, including releases."""

    def __init__(self, source: VoiceSource, count: int | None = None) -> None:
        self._idle: list[_Voice] = []
        self._create: Callable[[], Synth] | None = None
        if hasattr(source, 'create_voice'):
            self._create = source.create_voice
        elif hasattr(source, 'env') and not isinstance(source, type):
            self._idle.append(_Voice(cast(Synth, source)))
            count = 1
        else:
            self._create = cast(Callable[[], Synth], source)
        self.count = count
        # Held notes keep key-down order, even when their voice is stolen.
        self._held: dict[int, float] = {}
        self._assigned: dict[int, _Voice] = {}

    def _allocate(self, mnote: int) -> _Voice:
        if mnote in self._assigned:
            return self._assigned.pop(mnote)
        if self._idle:
            return self._idle.pop()
        if self.count is None or len(self._assigned) < self.count:
            assert self._create is not None
            return _Voice(self._create())
        # Released voices are reinserted in note-off order.
        for note, voice in self._assigned.items():
            if not voice.gate:
                return self._assigned.pop(note)
        oldest = next(note for note in self._held if note in self._assigned)
        return self._assigned.pop(oldest)

    def note_on(self, _channel: Any, mnote: int, volume: float) -> None:
        if self.count == 0:
            return
        voice = self._allocate(mnote)
        self._held.pop(mnote, None)
        self._held[mnote] = volume
        voice.assign(mnote, volume)
        self._assigned[mnote] = voice

    def note_off(self, _channel: Any, mnote: int) -> None:
        if mnote not in self._held:
            return
        del self._held[mnote]
        voice = self._assigned.pop(mnote, None)
        if voice is None:
            return
        if len(self._held) > len(self._assigned):
            note = next(n for n in reversed(self._held) if n not in self._assigned)
            voice.assign(note, self._held[note])
            self._assigned[note] = voice
        else:
            voice.gate = False
            voice.trigger = False
            self._assigned[mnote] = voice

    def __len__(self) -> int:
        return len(self._assigned)

    def __call__(self, result: AudioBuf | None = None) -> AudioBuf:
        result = pass_buf(result, 2)
        finished: list[int] = []
        for note, voice in self._assigned.items():
            result += voice.render()
            if not voice.gate and not voice.synth.env.active:
                finished.append(note)
        for note in finished:
            voice = self._assigned.pop(note)
            if self.count is not None:
                self._idle.append(voice)
        return result


class Player:
    def __init__(self) -> None:
        self.channels: dict[int, Any] = {}

    def set_voice(self, channel: int, env_synth: Any) -> None:
        self.channels[channel] = env_synth

    def note_on(self, channel: int, mnote: int, volume: float) -> None:
        self.channels[channel].note_on(channel, mnote, volume)

    def note_off(self, channel: int, mnote: int) -> None:
        try:
            self.channels[channel].note_off(channel, mnote)
        except KeyError:
            pass

    def __len__(self) -> int:
        return len(self.channels)

    def __call__(self, result: AudioBuf | None = None) -> AudioBuf:
        result = pass_buf(result, 2)
        for es in self.channels.values():
            result = es(result)
        return result


def midi_player(ctl: Any, player: Player) -> None:
    notes = ctl['midi_notes']
    while notes:
        etype, (ch, note, velocity) = notes.popleft()
        print(time.time(), etype, ch, note)
        if etype == 0:
            player.note_off(ch, note)
        elif etype == 1:
            player.note_on(ch, note, velocity / 127)


def kbd_player(
    channel: int = 0,
    octave: int = 4,
    volume: float = 1.0,
) -> Callable[[Any, Player], None]:
    from . import keys

    state: set[Any] = set()

    def step(ctl: Any, player: Player) -> None:
        nonlocal state
        old_state = set(state)
        pressed = set(it for it in getattr(ctl, 'keys', []) if it in keys.KEYNOTES)
        state = pressed

        for key in old_state - pressed:
            player.note_off(channel, 12 * octave + keys.KEYNOTES[key])

        for key in pressed - old_state:
            player.note_on(channel, 12 * octave + keys.KEYNOTES[key], volume)

    return step


def fft_plot(signal: SampleBuf, window: int = 2048, crop: int = 0) -> tuple[Any, Any]:
    return np.fft.rfftfreq(window, 1 / FREQ)[crop:], 2 / window * np.abs(
        np.fft.rfft(signal, window)
    )[crop:]


def open_wav(fname: str, fmt: int = 3) -> wave.Wave_write:
    wave.WAVE_FORMAT_PCM = fmt  # type: ignore[misc]  # float
    f = wave.open(fname, 'wb')
    f.setnchannels(1)
    f.setsampwidth(4 if fmt == 3 else 2)
    f.setframerate(FREQ)
    return f


def scream(fn: Callable[P, R]) -> Callable[P, R | None]:
    def inner(*args: P.args, **kwargs: P.kwargs) -> R | None:
        try:
            return fn(*args, **kwargs)
        except:
            import traceback

            traceback.print_exc()
            return None

    return inner


def fps(duration: float = 1.0) -> int:
    return int(duration * FREQ / BUFSIZE)


def sps(duration: float = 1.0) -> int:
    return int(duration * FREQ)


def poly_saw() -> Callable[..., SampleBuf]:
    result = ensure_buf(0)

    def sgen(p: phasor, *args: Any) -> SampleBuf:
        cfilters.lib.poly_saw(addr(result), addr(p.sig), addr(p.fdelta), len(result))
        return result

    return sgen


def poly_square() -> Callable[..., SampleBuf]:
    result = ensure_buf(0)
    pwbuf = ensure_buf(0)

    def sgen(p: phasor, pw: float | SampleBuf = 0.0) -> SampleBuf:
        pw_value: SampleBuf = ensure_buf(  # type: ignore[call-overload]
            np.clip(pw, 0.0, 0.45), out=pwbuf
        )
        cfilters.lib.poly_square(
            addr(result), addr(p.sig), addr(p.fdelta), addr(pw_value), len(result)
        )
        return result

    return sgen


class _filter_processor:
    def __init__(self, fn: Any, scount: int) -> None:
        self.fn = fn
        self.result = np.empty((MAX_CHANNELS, BUFSIZE), dtype=np.float32)
        self.state = np.zeros((MAX_CHANNELS, scount + 1), dtype=np.float32)
        self.state[:, 0] = FREQ
        self.ra = [addr(self.result[i]) for i in range(MAX_CHANNELS)]
        self.sa = [addr(self.state[i]) for i in range(MAX_CHANNELS)]

    @overload
    def __call__(
        self,
        data: SampleBuf,
        cutoff: float | SampleBuf,
        resonance: float = 0.0,
    ) -> SampleBuf: ...

    @overload
    def __call__(
        self,
        data: AudioBuf,
        cutoff: float | SampleBuf,
        resonance: float = 0.0,
    ) -> AudioBuf: ...

    def __call__(
        self,
        data: SampleBuf | AudioBuf,
        cutoff: float | SampleBuf,
        resonance: float = 0.0,
    ) -> SampleBuf | AudioBuf:
        alpha = ensure_buf(cutoff)
        n = data.shape[-1]
        if data.ndim == 1:
            self.fn(self.ra[0], addr(data), n, addr(alpha), resonance, self.sa[0])  # type: ignore[arg-type]
            return self.result[0]

        ndata: AudioBuf = data  # type: ignore[assignment]
        for i in range(ndata.shape[0]):
            self.fn(self.ra[i], addr(ndata[i]), n, addr(alpha), resonance, self.sa[i])
        return self.result[: ndata.shape[0]]


def make_filter(fn: Any, scount: int) -> Callable[[], _filter_processor]:
    return partial(_filter_processor, fn, scount)


lowpass_orig = make_filter(cfilters.lib.lowpass, 2)


class filters:
    bqlp = make_filter(cfilters.lib.bqlp, 4)
    flt12 = make_filter(cfilters.lib.flt12, 2)
    pdvcf = make_filter(cfilters.lib.pdvcf, 2)
    moog = make_filter(cfilters.lib.moog, 7)
    pole2 = make_filter(cfilters.lib.pole2, 2)
    lowpass = lowpass_orig


class dcfilter:
    def __init__(self, cutoff: float = 20.0) -> None:
        self.r = 1 - (math.pi * 2 * cutoff / FREQ)
        self.result = np.empty((MAX_CHANNELS, BUFSIZE), dtype=np.float32)
        self.state = np.zeros((MAX_CHANNELS, 2), dtype=np.float32)
        self.ra = [addr(self.result[i]) for i in range(MAX_CHANNELS)]
        self.sa = [addr(self.state[i]) for i in range(MAX_CHANNELS)]

    @overload
    def __call__(self, data: SampleBuf) -> SampleBuf: ...

    @overload
    def __call__(self, data: AudioBuf) -> AudioBuf: ...

    def __call__(self, data: SampleBuf | AudioBuf) -> SampleBuf | AudioBuf:
        n = data.shape[-1]
        if data.ndim == 1:
            cfilters.dcfilter(self.ra[0], addr(data), n, self.sa[0], self.r)  # type: ignore[arg-type]
            return self.result[0]

        ndata: AudioBuf = data  # type: ignore[assignment]
        for i in range(ndata.shape[0]):
            cfilters.dcfilter(self.ra[i], addr(ndata[i]), n, self.sa[i], self.r)
        return self.result[: ndata.shape[0]]


def delay(
    max_duration: float = 0.5,
) -> Callable[
    [SampleBuf, float | np.ndarray[tuple[int], np.dtype[np.int32]], float],
    SampleBuf,
]:
    buf = cfilters.init_ring_buf(sps(max_duration))
    result = np.zeros(BUFSIZE, dtype=np.float32)

    def process(
        sig: SampleBuf,
        delay: float | np.ndarray[tuple[int], np.dtype[np.int32]],
        feedback: float,
    ) -> SampleBuf:
        shift = ensure_buf(delay, np.int32)
        cfilters.delmix(buf, result, sig, shift, feedback)
        return result

    return process


def allpass(max_duration: float = 0.1) -> Callable[[SampleBuf, float, float], SampleBuf]:
    buf = cfilters.init_ring_buf(sps(max_duration))
    result = np.zeros(BUFSIZE, dtype=np.float32)

    def process(sig: SampleBuf, delay: float, gain: float) -> SampleBuf:
        cfilters.allpass(buf, result, sig, sps(delay / 1000), gain)
        return result

    return process


def reverb(max_duration: float = 0.5) -> Callable[[AnyBuf, float, float], AudioBuf]:
    buf_a = cfilters.init_ring_buf(sps(max_duration))
    buf_b = cfilters.init_ring_buf(sps(max_duration))
    result = np.zeros((2, BUFSIZE), dtype=np.float32)

    def process(sig: AnyBuf, delay: float, feedback: float) -> AudioBuf:
        audio = as_audio(sig)
        src_l = audio[0]
        src_r = audio[1] if audio.shape[0] > 1 else src_l
        delay_b = delay * 1.618
        cfilters.revmix(
            buf_a,
            buf_b,
            result,
            src_l,
            src_r,
            sps(delay / 1000),
            sps(delay_b / 1000),
            feedback,
        )
        return result

    return process


class Buffer:
    def __init__(self, duration: float, dtype: Any = np.float32) -> None:
        self.length = sps(duration)
        self.buf: np.ndarray[tuple[int], np.dtype[Any]] = ensure_buf(
            0, dtype=dtype, size=self.length * 2
        )
        self.pos = 0

    def write(self, data: np.ndarray[tuple[int], np.dtype[Any]]) -> None:
        dlen = len(data)
        assert dlen <= self.length
        p2 = self.pos + self.length
        self.buf[self.pos : self.pos + dlen] = data
        if p2 + dlen >= self.length * 2:
            rest = (p2 + dlen + 1) % (self.length * 2)
            self.buf[p2 : p2 + dlen - rest] = data[:-rest]
            self.buf[:rest] = data[-rest:]
        else:
            self.buf[p2 : p2 + dlen] = data
        self.pos = (self.pos + dlen) % self.length

    def get(
        self,
        duration: float | None = None,
    ) -> np.ndarray[tuple[int], np.dtype[Any]]:
        if duration:
            size = sps(duration)
            assert size <= self.length
        else:
            size = self.length

        p = (self.pos - size) % self.length
        return self.buf[p : p + size]


def env_adsr(
    last: float = 0.0,
    stopped: bool = False,
    wait_decay: bool = False,
    stop: int = 0,
    rise_k: float = 1.0,
    fall_k: float = 1.0,
    glide: float = 10.0,
) -> ADSREnvelope:
    gwait_decay = wait_decay
    state = cfilters.env_init(FREQ, last, rise_k, fall_k, glide)
    state.stop = stop
    if not stopped:
        state.stage = cfilters.STAGE_ATTACK

    zero = np.zeros(BUFSIZE, dtype=np.float32)
    result = np.zeros(BUFSIZE, dtype=np.float32)
    previous_gate = False
    previous_trigger = False

    def do_stop(wait_decay: bool | None = None) -> None:
        if wait_decay is None:
            wait_decay = gwait_decay
        state.stop = 1 if wait_decay else 2

    def do_trigger() -> None:
        sgen.active = True  # type: ignore[attr-defined]
        state.stage = cfilters.STAGE_ATTACK
        state.elapsed = 0
        state.stop = stop

    def control_high(value: float | SampleBuf | None) -> bool:
        if value is None:
            return False
        if isinstance(value, np.ndarray):
            return bool(value[0] > 0)
        return value > 0

    def sgen(
        attack: float,
        decay: float,
        sustain: float,
        release: float,
        hold: float = 0.0,
        gate: float | SampleBuf | None = None,
        trigger: float | SampleBuf | None = None,
    ) -> SampleBuf:
        nonlocal previous_gate, previous_trigger

        if gate is not None or trigger is not None:
            gate_high = control_high(gate)
            trigger_high = control_high(trigger)
            effective_gate = gate_high or trigger_high
            previous_effective_gate = previous_gate or previous_trigger

            if trigger_high or (gate_high and not previous_gate):
                do_trigger()
            elif previous_effective_gate and not effective_gate:
                do_stop()

            previous_gate = gate_high
            previous_trigger = trigger_high

        if state.stage == cfilters.STAGE_OFF:
            sgen.active = False  # type: ignore[attr-defined]
            return zero

        cfilters.lib.env_adsr_exp(
            addr(result), BUFSIZE, state, attack, hold, decay, sustain, release
        )
        sgen.active = state.stage != cfilters.STAGE_OFF  # type: ignore[attr-defined]
        sgen.last = state.last  # type: ignore[attr-defined]
        return result

    sgen.active = not stopped  # type: ignore[attr-defined]
    sgen.last = last  # type: ignore[attr-defined]
    sgen.stop = do_stop  # type: ignore[attr-defined]
    sgen.trigger = do_trigger  # type: ignore[attr-defined]
    return cast(ADSREnvelope, sgen)


def env_ahr(
    last: float = 0.0,
    rise_k: float = 1.0,
    fall_k: float = 1.0,
    glide: float = 10.0,
) -> AHREnvelope:
    gen = env_adsr(last, stop=2, rise_k=rise_k, fall_k=fall_k, glide=glide)

    def sgen(attack: float, hold: float, release: float) -> SampleBuf:
        result = gen(attack, 0.0, 0.0, release, hold=hold)
        sgen.active = gen.active  # type: ignore[attr-defined]
        sgen.last = gen.last  # type: ignore[attr-defined]
        return result

    sgen.active = gen.active  # type: ignore[attr-defined]
    sgen.stop = gen.stop  # type: ignore[attr-defined]
    sgen.trigger = gen.trigger  # type: ignore[attr-defined]
    return cast(AHREnvelope, sgen)


def play(
    ctl: MasterVolume,
    gen: AnyStream | Callable[[], AnyBuf | None],
    dist_cb: Callable[[], None] | None = None,
    wavfile: Any = None,
    stop: Any = None,
) -> None:
    import sounddevice as sd  # type: ignore[import-untyped]

    dc = dcfilter()
    stream = sd.OutputStream(FREQ, 0, 'default', 2, dtype='float32', latency=0.03)
    device_buf = np.empty((BUFSIZE, 2), dtype=np.float32)

    stream.start()
    g = ensure_gen(gen)
    while (frame := g()) is not None:
        if stop and stop.is_set():
            break
        frame = dc(frame)
        frame *= ctl.master_volume

        if np.max(np.abs(frame)) >= 1:
            if dist_cb:
                dist_cb()
            else:
                print('Distortion!!!')

        frame[frame > 0.99] = 0.99
        frame[frame < -0.99] = -0.99

        device_buf[:] = as_audio(frame).T
        af = stream.write_available
        if stream.write(device_buf):
            print('Underflow!!!', af)

    stream.stop()


def play_sdl(
    ctl: MasterVolume,
    gen: SampleStream,
    dist_cb: Callable[[], None] | None = None,
    wavfile: Any = None,
    stop: Any = None,
) -> None:
    from ctypes import byref, memmove

    import sdl2

    cnt = 0
    max_p = 0.0
    dc = dcfilter()
    lastbuf = Buffer(3.0, dtype=np.int16)

    def handle_sound(_userdata: Any, stream: Any, length: int) -> None:
        nonlocal cnt, max_p
        s = time.perf_counter()

        frame = next(gen, None)
        if frame is None:
            return

        frame = dc(frame)
        frame *= ctl.master_volume
        if np.max(np.abs(frame)) >= 1:
            if dist_cb:
                dist_cb()
            else:
                print('Distortion!!!')

        frame[frame > 0.99] = 0.99
        frame[frame < -0.99] = -0.99
        pcm_frame = (frame * 32767).astype(np.int16)

        memmove(stream, pcm_frame.ctypes.data, length)

        lastbuf.write(pcm_frame)
        if wavfile:
            wavfile.writeframesraw(pcm_frame)

        dur = time.perf_counter() - s
        if dur > max_p:
            max_p = dur

    sdl2.SDL_Init(sdl2.SDL_INIT_AUDIO)
    spec = sdl2.SDL_AudioSpec(
        FREQ, sdl2.AUDIO_S16LSB, 1, BUFSIZE, sdl2.SDL_AudioCallback(handle_sound)
    )
    target = sdl2.SDL_AudioSpec(0, 0, 0, 0)
    dev = sdl2.SDL_OpenAudioDevice(None, 0, byref(spec), byref(target), 0)
    assert target.freq == FREQ, target.freq
    assert target.size == BUFSIZE * 2, target.size

    sdl2.SDL_PauseAudioDevice(dev, 0)

    if stop:
        stop.wait()
    else:
        while True:
            time.sleep(1000)

    print('@@ max process time', max_p)
    sdl2.SDL_CloseAudioDevice(dev)

    with open_wav('/tmp/debug.wav', 1) as dw:
        dw.writeframesraw(lastbuf.get())


def render_to_file(
    fname: str,
    ctl: MasterVolume,
    gen: SampleStream,
    duration: float,
) -> None:
    with open_wav(fname) as f:
        for _ in range(fps(duration)):
            frame = next(gen, None)
            if frame is None:
                break
            frame *= ctl.master_volume
            f.writeframes(frame)
