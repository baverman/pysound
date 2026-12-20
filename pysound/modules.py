from collections.abc import Callable, Iterator
from typing import Any, Protocol

from pysound import core
from pysound.types import AudioBuf, SampleBuf


class ReverbCtl(Protocol):
    reverb: float
    decay: float


class VolumeCtl(Protocol):
    volume: float


def reverb(ctl: ReverbCtl) -> core.Effect:
    ap = core.allpass()
    lowpass = core.filters.lowpass()
    reverb = core.reverb()

    def process(dry: AudioBuf) -> AudioBuf:
        wet = reverb(lowpass(ap(dry, 7, 0.9), 0.1), 53, ctl.decay)
        wet *= ctl.reverb
        dry += wet
        return dry

    return process


def volume(ctl: VolumeCtl) -> core.Effect:
    def process(buf: AudioBuf) -> AudioBuf:
        buf *= ctl.volume
        return buf

    return process

type EventAction = tuple[Callable[..., Any], tuple[Any, ...]]
type TimedEvent = tuple[int, EventAction]


class EventSlice:
    def __init__(self, events: list[TimedEvent]) -> None:
        self.events = events
        self.pos = 0

    def iter_until(self, ts: int) -> Iterator[EventAction]:
        e = self.events
        i = self.pos
        el = len(e)
        while i < el:
            if e[i][0] > ts:
                break
            yield e[i][1]
            i += 1
        self.pos = i


class arp:
    def __init__(self, ctl: Any, tempo: core.Tempo, player: Any) -> None:
        self.ctl = ctl
        self.tempo = tempo
        self.player = player
        self.scnt = 0
        self.pcnt = 0
        self.notes: list[tuple[int, float]] = []
        self.es: EventSlice | None = None
        self.nchanged = False
        self.oldtempo = 0.0

    def note_on(self, _channel: Any, mnote: int, volume: float) -> None:
        self.notes.append((mnote, volume))
        self.nchanged = True

    def note_off(self, _channel: Any, mnote: int) -> None:
        self.notes = [it for it in self.notes if it[0] != mnote]
        self.nchanged = True

    def make_events(
        self,
        notes: list[tuple[int, float]],
    ) -> tuple[list[TimedEvent], int, float]:
        bl = int(self.ctl.length)
        bd = int(self.ctl.div)
        ol = int(self.ctl.octaves)
        tempo = self.tempo.tempo
        bscnt = int(60 / tempo * core.FREQ * 4 / bd)
        result: list[TimedEvent] = []
        s = 0
        bi = 0
        while bi < bl:
            for o in range(ol + 1):
                for n, v in notes:
                    if bi >= bl:
                        break
                    n = n + o * 12
                    result.extend(
                        (
                            (s, (self.player.note_on, (None, n, v))),
                            (
                                s + bscnt - core.BUFSIZE,
                                (self.player.note_off, (None, n)),
                            ),
                        )
                    )
                    s += bscnt
                    bi += 1
        return result, s, tempo

    def __call__(self, result: SampleBuf | None = None) -> SampleBuf:
        result = core.pass_buf(result)

        if (not self.es or self.scnt < core.BUFSIZE) and (
            self.nchanged or self.oldtempo != self.tempo.tempo
        ):
            n = self.notes[:]
            if n:
                self.nchanged = False
                self.scnt = 0
                events, self.pcnt, self.oldtempo = self.make_events(n)
                self.es = EventSlice(events)

        if self.es:
            for action, args in self.es.iter_until(self.scnt + core.BUFSIZE // 3):
                action(*args)

        result += self.player(result)

        self.scnt += core.BUFSIZE
        if self.scnt > self.pcnt:
            self.scnt -= self.pcnt
            n = self.notes[:]
            if n:
                if self.es:
                    self.es.pos = 0
            else:
                self.es = None

        return result
