# PD tutorial creating Roland SH-101 https://youtu.be/yni40cs8W24

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np

import pysound as ps
from pysound import (
    dcfilter,
    ensure_buf,
    filters,
    line,
    noise,
    phasor,
    phasor_apply,
    poly_saw,
    poly_square,
    ptof,
    shold,
    sinsum,
    square_partials,
)
from pysound.gui import VScale, field, invpow2, pow2, pow3
from pysound.types import AnyBuf, SampleBuf

square_t = sinsum(2048, square_partials(20))

OCTAVES = (2.0, 1.0, 0.0, -1.0, -2.0)


@dataclass
class Lfo:
    rate: float = field(0, range=(0, 100), map=pow3, widget=VScale)
    form: int = field(0, choices=('tri', 'square', 'shold', 'noise'), label='Type')


@dataclass
class Vco:
    porta: float = field(0, range=(0, 200), widget=VScale)
    mod: float = field(0, range=(0, 1), map=pow3, widget=VScale)
    octave: int = field(2, choices=('2', '4', '8', '16', '32'))
    pw: float = field(0, range=(0, 0.4), widget=VScale)
    pw_mod: int = field(1, choices=('LFO', 'MAN', 'ENV'), label='PW Mod')


@dataclass
class Mixer:
    square: float = field(1, range=(0, 1), label='Sqr', widget=VScale)
    saw: float = field(0, range=(0, 1), widget=VScale)
    sub: float = field(0, range=(0, 1), widget=VScale)
    sub_type: int = field(0, choices=('1 oct', '2 oct', '2 pulse'), label='Sub Type')
    noise: float = field(0, range=(0, 1), widget=VScale)


@dataclass
class Vcf:
    cutoff: float = field(0.7, range=(0, 1), label='Freq', widget=VScale, map=pow2)
    resonance: float = field(0.7, range=(0, 1), label='Res', widget=VScale)
    env: float = field(0, range=(0, 1), widget=VScale)
    mod: float = field(0, range=(0, 1), widget=VScale)
    kbd: float = field(0, range=(0, 1), label='Kbd', widget=VScale)


@dataclass
class Env:
    attack: float = field(8, range=(1, 5000), map=pow3, label='A', widget=VScale)
    decay: float = field(200, range=(1, 10000), map=pow3, label='D', widget=VScale)
    sustain: float = field(0, range=(0, 1), label='S', widget=VScale)
    release: float = field(0, range=(1, 10000), map=pow3, label='R', widget=VScale)


@dataclass
class Fx:
    volume: float = field(1, range=(0, 1), label='Vol', nl=True)
    reverb: float = field(0.1, range=(0, 1), label='Rev')
    decay: float = field(0.9, range=(0.6, 0.999), label='Decay', map=invpow2)


@dataclass
class Vca:
    mode: int = field(1, choices=('Env', 'Gate'))


@dataclass(kw_only=True)
class Sh101:
    fx: Fx
    lfo: Lfo
    vco: Vco
    mixer: Mixer
    vcf: Vcf
    vca: Vca
    env: Env


class LfoFrame:
    def __init__(
        self,
        phase: SampleBuf,
        form: int,
        hold: Callable[[SampleBuf, SampleBuf], SampleBuf],
        lowpass: Callable[[SampleBuf, float | SampleBuf, float], SampleBuf],
    ) -> None:
        self.phase = phase
        self.form = form
        self.hold = hold
        self.lowpass = lowpass

    @cached_property
    def triangle(self) -> SampleBuf:
        return abs(self.phase - 0.5) * 2

    @cached_property
    def square(self) -> SampleBuf:
        return (self.phase > 0.5).astype(np.float32)  # type: ignore[return-value]

    @cached_property
    def sample_hold(self) -> SampleBuf:
        source = (noise() + 1) / 2
        return self.lowpass(self.hold(source, self.phase), 0.1, 0.0)

    @cached_property
    def random(self) -> SampleBuf:
        return (noise() + 1) / 2

    @cached_property
    def selected(self) -> SampleBuf:
        if self.form == 0:
            return self.triangle
        if self.form == 1:
            return self.square
        if self.form == 2:
            return self.sample_hold
        return self.random


def vco(
    ctl: Sh101,
) -> Callable[[float | SampleBuf, LfoFrame, SampleBuf], SampleBuf]:
    saw_g = poly_saw()
    sqr_g = poly_square()
    sub_sqr_g = poly_square()
    pw_line = line(ctl.vco.pw)
    dc1 = dcfilter()
    dc2 = dcfilter()
    p = phasor()
    psub = phasor()

    def gen(
        pitch: float | SampleBuf,
        lfo: LfoFrame,
        env_value: SampleBuf,
    ) -> SampleBuf:
        base_pitch = pitch
        if ctl.lfo.form == 3:
            # compensate for mean freq
            a = ctl.vco.mod * 2
            x = a * math.log(2)
            bias = math.log2(math.sinh(x) / x) if x else 0.0
            pitch = pitch + (lfo.selected - 0.5) * 2 * a - bias
        else:
            # lfo [0, 1] -> +/- 4 semitones pitch
            mod_mult = 2 * 4 / 12
            pitch = pitch + ctl.vco.mod * (lfo.selected - 0.5) * mod_mult

        if ctl.vco.pw_mod == 0:
            pw = ctl.vco.pw * lfo.triangle
        elif ctl.vco.pw_mod == 1:
            pw = pw_line(ctl.vco.pw, 10)
        else:
            pw = ctl.vco.pw * env_value

        p(ptof(pitch))
        saw = saw_g(p)
        square = dc1(sqr_g(p, pw))

        if ctl.mixer.sub_type > 0:
            sub_pitch = base_pitch - 2
        else:
            sub_pitch = base_pitch - 1

        psig = psub(ptof(sub_pitch))

        if ctl.mixer.sub_type == 2:
            sub = dc2(sub_sqr_g(psub, 0.166))
        else:
            sub = dc2(phasor_apply(psig, square_t))

        return (
            square * ctl.mixer.square
            + saw * ctl.mixer.saw
            + sub * ctl.mixer.sub
            + noise() * ctl.mixer.noise / 2
        ) / 4

    return gen


def vcf(ctl: Sh101) -> Callable[[SampleBuf, SampleBuf, SampleBuf], SampleBuf]:
    lp = filters.moog()

    def process(sig: SampleBuf, env_value: SampleBuf, lfo_value: SampleBuf) -> SampleBuf:
        alpha = (ctl.vcf.cutoff + ctl.vcf.mod * lfo_value + ctl.vcf.env * env_value) ** 2
        return lp(sig, alpha, ctl.vcf.resonance)

    return process


def lfo(ctl: Sh101) -> Callable[[], LfoFrame]:
    p = phasor()
    sh = shold()
    lp = filters.lowpass()

    def sgen() -> LfoFrame:
        phase = p(ctl.lfo.rate)
        return LfoFrame(phase, ctl.lfo.form, sh, lp)

    return sgen


def synth(ctl: Sh101) -> ps.Synth:
    env = ps.env_adsr(stopped=True, wait_decay=True)
    vco_s = vco(ctl)
    vcf_p = vcf(ctl)
    lfo_s = lfo(ctl)
    pitch_line = line()
    gate_filter = filters.lowpass()

    @ps.synth(env)
    def gen(params: ps.Params) -> AnyBuf:
        base_pitch = params.pitch + OCTAVES[int(ctl.vco.octave)]
        porta = ctl.vco.porta
        pitch = pitch_line(base_pitch, porta) if porta > 0 else base_pitch
        lfo_frame = lfo_s()
        env_value = env(
            ctl.env.attack,
            ctl.env.decay,
            ctl.env.sustain,
            ctl.env.release,
            gate=params.gate,
            trigger=params.trigger,
        )
        gate_value = gate_filter(ensure_buf(params.gate), 0.05)
        ev = gate_value if ctl.vca.mode == 1 else env_value
        return (
            vcf_p(
                vco_s(pitch, lfo_frame, env_value),
                env_value,
                lfo_frame.selected,
            )
            * ev
        )

    return gen
