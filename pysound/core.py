import math
import random
import time
import wave
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any, Protocol, cast, overload

import numpy as np

from . import cfilters
from .cfilters import addr
from .types import SampleBuf, SampleStream, cast_sample_buf

# FREQ = 44100
FREQ = 48000
BUFSIZE = 512

tau = np.pi * 2


class MasterVolume(Protocol):
    """State carrying the output gain."""

    master_volume: float


class Tempo(Protocol):
    """State carrying the tempo in beats per minute."""

    tempo: float


class ADSREnvelope(Protocol):
    active: bool
    last: float

    def __call__(
        self,
        attack: float,
        decay: float,
        sustain: float,
        release: float,
        hold: float = 0.0,
    ) -> SampleBuf: ...

    def stop(self, wait_decay: bool | None = None) -> None: ...

    def trigger(self) -> None: ...


class AHREnvelope(Protocol):
    active: bool
    last: float

    def __call__(self, attack: float, hold: float, release: float) -> SampleBuf: ...

    def stop(self, wait_decay: bool | None = None) -> None: ...

    def trigger(self) -> None: ...


class FilterProcessor(Protocol):
    def __call__(
        self,
        data: SampleBuf,
        cutoff: float | SampleBuf,
        resonance: float = 0.0,
    ) -> SampleBuf: ...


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


def sinsum(steps: int, partials: Iterable[float]) -> tuple[SampleBuf, SampleBuf]:
    x = np.linspace(0, 1, steps, endpoint=False, dtype=np.float32)
    y = np.zeros(steps, dtype=np.float32)
    for p, v in enumerate(partials, 1):
        y = cast_sample_buf(y + v * np.sin(x * tau * p))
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


def pass_buf(buf: SampleBuf | None) -> SampleBuf:
    if buf is None:
        buf = np.full(BUFSIZE, 0, dtype=np.float32)
    return buf


def square() -> Callable[[float | SampleBuf, float | SampleBuf], SampleBuf]:
    o = phasor()

    def sig(f: float | SampleBuf, duty: float | SampleBuf) -> SampleBuf:
        return (o(f) > ensure_buf(duty)).astype(np.float32) * 2.0 - 1.0

    return sig


def noise() -> SampleBuf:
    return np.random.rand(BUFSIZE).astype(np.float32) * 2.0 - 1.0


def seed_noise(seed: int | None = None) -> Callable[[], SampleBuf]:
    state = np.random.RandomState(seed)

    def process() -> SampleBuf:
        return state.rand(BUFSIZE).astype(np.float32) * 2.0 - 1.0

    return process


def seed_noise2(seed: int | None = None) -> Callable[[], SampleBuf]:
    state = np.random.RandomState(seed)

    def process() -> SampleBuf:
        return (state.rand(BUFSIZE).astype(np.float32) > 0.5) * 2.0 - 1.0

    return process


def line(last: float = 0.0) -> Callable[[float, float], SampleBuf]:
    e = np.full(BUFSIZE, 0, dtype=np.float32)
    samples = 0
    cnt = 0

    def pgen(value: float, duration: float) -> SampleBuf:
        nonlocal last, e, samples, cnt
        if value != last:
            samples = 0
            cnt = sps(duration / 1000)
            e = np.concatenate(
                [
                    np.linspace(last, value, cnt, endpoint=False, dtype=np.float32),
                    np.full(BUFSIZE, value, dtype=np.float32),
                ]
            )

        if samples < cnt:
            result = e[samples : samples + BUFSIZE]
        else:
            result = e[-BUFSIZE:]

        samples += BUFSIZE
        last = result[-1]
        return result

    return pgen


@dataclass
class Voice:
    """Per-note parameters handed to a synth."""

    mnote: int = 0
    freq: float = 0.0
    volume: float = 0.0
    env: Any = None


class mono:
    def __init__(
        self, ctl: Any, synth: Callable[[Any, Voice], Any], retrigger: bool = True
    ) -> None:
        self.ctl = ctl
        self.params = Voice(freq=1, mnote=1)
        self.gen: Callable[[], SampleBuf | None] = ensure_gen(synth(ctl, self.params))
        self.params.env.stop(False)
        self.mnote: int | None = None
        self.vol_line = line()
        self.stack: list[tuple[int, float]] = []
        self.retrigger = retrigger

    def note_on(self, _channel: Any, mnote: int, volume: float) -> None:
        if self.mnote is not None:
            self.stack.append((self.mnote, self.params.volume))
        self.mnote = mnote
        self.params.mnote = mnote
        self.params.freq = mtof(mnote)
        self.params.volume = volume
        if not self.stack or self.retrigger:
            self.params.env.trigger()

    def remove(self, _channel: Any, mnote: int) -> None:
        if mnote != self.mnote:
            self.stack = [(note, volume) for note, volume in self.stack if note != mnote]
            return
        if self.stack:
            self.mnote, volume = self.stack.pop()
            self.params.freq = mtof(self.mnote)
            self.params.mnote = self.mnote
            self.params.volume = volume
            if self.retrigger:
                self.params.env.trigger()
        else:
            self.mnote = None
            self.params.env.stop()

    note_off = remove

    def __call__(self, result: SampleBuf | None = None) -> SampleBuf:
        result = pass_buf(result)
        data = self.gen()
        if data is None:
            return result
        result += data * self.vol_line(self.params.volume, 10) * getattr(self.ctl, 'volume', 1.0)
        return result


def ensure_gen(
    thing: SampleStream | Callable[[], SampleBuf | None],
) -> Callable[[], SampleBuf | None]:
    if hasattr(thing, '__iter__'):
        iterator = cast(SampleStream, thing)

        def gen() -> SampleBuf | None:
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


class poly:
    def __init__(self, ctl: Any, synth: Callable[[Any, Voice], Any]) -> None:
        self.ctl = ctl
        self.synth = synth
        self.gens: dict[Any, tuple[Voice, Callable[[], SampleBuf | None]]] = {}

    def note_on(self, _channel: Any, mnote: int, volume: float) -> None:
        params = Voice(mnote=mnote, freq=mtof(mnote), volume=volume)
        gen = ensure_gen(self.synth(self.ctl, params))
        self.gens[mnote] = params, gen

    def note_off(self, _channel: Any, mnote: int) -> None:
        if mnote in self.gens:
            v = self.gens.pop(mnote)
            v[0].env.stop()
            self.gens[v[1]] = v

    def __len__(self) -> int:
        return len(self.gens)

    def __call__(self, result: SampleBuf | None = None) -> SampleBuf:
        toremove = []
        result = pass_buf(result)

        for key, (p, g) in self.gens.items():
            if p.env.active:
                data = g()
                if data is None:
                    toremove.append(key)
                    continue
                result += data * p.volume * getattr(self.ctl, 'volume', 1.0)
            else:
                toremove.append(key)

        for it in toremove:
            self.gens.pop(it)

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

    def __call__(self, result: SampleBuf | None = None) -> SampleBuf:
        result = pass_buf(result)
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


def scream(fn: Callable[..., Any]) -> Callable[..., Any]:
    def inner(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except:
            import traceback

            traceback.print_exc()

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
        pw = ensure_buf(np.clip(pw, 0.0, 0.45), out=pwbuf)
        cfilters.lib.poly_square(addr(result), addr(p.sig), addr(p.fdelta), addr(pw), len(result))
        return result

    return sgen


def make_filter(
    fn: Any,
    scount: int,
) -> Callable[[], FilterProcessor]:
    def filter_constructor() -> FilterProcessor:
        result = np.empty(BUFSIZE, dtype=np.float32)
        state = np.zeros(scount + 1, dtype=np.float32)
        state[0] = FREQ
        ra = addr(result)
        sa = addr(state)

        def sig(
            data: SampleBuf,
            cutoff: float | SampleBuf,
            resonance: float = 0.0,
        ) -> SampleBuf:
            alpha = ensure_buf(cutoff)
            fn(ra, addr(data), len(data), addr(alpha), resonance, sa)
            return result

        return sig

    return filter_constructor


lowpass_orig = make_filter(cfilters.lib.lowpass, 2)


class filters:
    bqlp = make_filter(cfilters.lib.bqlp, 4)
    flt12 = make_filter(cfilters.lib.flt12, 2)
    pdvcf = make_filter(cfilters.lib.pdvcf, 2)
    moog = make_filter(cfilters.lib.moog, 7)
    pole2 = make_filter(cfilters.lib.pole2, 2)
    lowpass = lowpass_orig


def dcfilter(cutoff: float = 20.0) -> Callable[[SampleBuf], SampleBuf]:
    r = 1 - (math.pi * 2 * cutoff / FREQ)
    result = np.empty(BUFSIZE, dtype=np.float32)
    state = np.zeros(2, dtype=np.float32)
    ra = addr(result)
    sa = addr(state)

    def sig(data: SampleBuf) -> SampleBuf:
        # print(state, sa[0], sa[1])
        cfilters.dcfilter(ra, addr(data), len(data), sa, r)
        return result

    return sig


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


def reverb(max_duration: float = 0.5) -> Callable[[SampleBuf, float, float], SampleBuf]:
    buf_a = cfilters.init_ring_buf(sps(max_duration))
    buf_b = cfilters.init_ring_buf(sps(max_duration))
    result = np.zeros(BUFSIZE, dtype=np.float32)

    def process(sig: SampleBuf, delay: float, feedback: float) -> SampleBuf:
        delay_b = delay * 1.618
        cfilters.revmix(buf_a, buf_b, result, sig, sps(delay / 1000), sps(delay_b / 1000), feedback)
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

    def sgen(
        attack: float,
        decay: float,
        sustain: float,
        release: float,
        hold: float = 0.0,
    ) -> SampleBuf:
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

    def do_stop(wait_decay: bool | None = None) -> None:
        if wait_decay is None:
            wait_decay = gwait_decay

        # if state.stage in (cfilters.STAGE_OFF, cfilters.STAGE_RELEASE):
        #     return

        state.stop = 1 if wait_decay else 2

    def do_trigger() -> None:
        sgen.active = True  # type: ignore[attr-defined]
        state.stage = cfilters.STAGE_ATTACK
        state.elapsed = 0
        state.stop = stop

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
    gen: SampleStream | Callable[[], SampleBuf | None],
    dist_cb: Callable[[], None] | None = None,
    wavfile: Any = None,
    stop: Any = None,
) -> None:
    import sounddevice as sd  # type: ignore[import-untyped]

    s = sd.OutputStream(FREQ, 0, 'default', 1, dtype='float32', latency=0.03)
    dc = dcfilter()

    s.start()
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

        af = s.write_available
        if s.write(frame):
            print('Underflow!!!', af)

    s.stop()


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
