from typing import Any

from .. import numpy as np
from ..types import AudioBuf, SampleBuf
from ._cfilters import ffi as ffi  # type: ignore[import-not-found]
from ._cfilters import lib as lib


def addr(arr: np.ndarray[tuple[int], np.dtype[Any]], t: str = 'float[]') -> Any:
    return ffi.from_buffer(t, arr)


dcfilter = lib.dcfilter
lowpass = lib.lowpass
delay_process = lib.delay_process


def init_ring_buf(length: int) -> tuple[Any, SampleBuf]:
    bits = length.bit_length()
    length = 1 << bits

    data = np.zeros(length, dtype=np.float32)

    buf = ffi.new('struct ring_buf *')
    buf.data = addr(data)
    buf.length = length
    buf.length_mask = length - 1
    buf.start = 0
    return buf, data


def delwrite(buf: tuple[Any, SampleBuf], data: SampleBuf) -> None:
    lib.delwrite(buf[0], addr(data), len(data))


def delmix(
    buf: tuple[Any, SampleBuf],
    dst: SampleBuf,
    src: SampleBuf,
    delay: np.ndarray[tuple[int], np.dtype[np.int32]],
    feedback: float,
) -> SampleBuf:
    lib.delmix(buf[0], addr(dst), addr(src), len(src), addr(delay, 'int32_t[]'), feedback)
    return dst


def allpass(
    buf: tuple[Any, SampleBuf],
    dst: SampleBuf,
    src: SampleBuf,
    delay: int,
    gain: float,
) -> SampleBuf:
    lib.allpass(buf[0], addr(dst), addr(src), len(src), delay, gain)
    return dst


def revmix(
    buf_a: tuple[Any, SampleBuf],
    buf_b: tuple[Any, SampleBuf],
    dst: AudioBuf,
    src_l: SampleBuf,
    src_r: SampleBuf,
    delay_a: int,
    delay_b: int,
    feedback: float,
) -> AudioBuf:
    lib.revmix(
        buf_a[0],
        buf_b[0],
        addr(dst[0]),
        addr(dst[1]),
        addr(src_l),
        addr(src_r),
        len(src_l),
        delay_a,
        delay_b,
        feedback,
    )
    return dst


def shold(dst: SampleBuf, src: SampleBuf, value: float, prev: float) -> SampleBuf:
    lib.shold(addr(dst), addr(src), len(src), value, prev)
    return dst


STAGE_OFF = 0
STAGE_ATTACK = 1
STAGE_HOLD = 2
STAGE_DECAY = 3
STAGE_SUSTAIN = 4
STAGE_RELEASE = 5


def env_init(
    srate: int,
    last: float = 0.0,
    rise_k: float = -2.0,
    fall_k: float = 4.0,
    glide: float = 10.0,
) -> Any:
    state = ffi.new('env_state *')
    state.srate = srate
    state.stage = STAGE_OFF
    state.stop = 0
    state.elapsed = 0
    state.last = last
    state.rise_k = rise_k
    state.fall_k = fall_k
    state.glide = glide
    return state
