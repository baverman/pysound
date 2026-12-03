from __future__ import annotations

import itertools
import re
import time
from collections.abc import Callable, Iterable, Iterator
from fractions import Fraction
from functools import lru_cache
from typing import Any, NamedTuple, Protocol, cast

from . import tonator

F = Fraction

LIT_NOTES = {n: i for i, n in enumerate('C.D.EF.G.A.B') if n != '.'}
OFFSETS = LIT_NOTES.copy()
OFFSETS.update((f'{k}#', v + 1) for k, v in LIT_NOTES.items())
OFFSETS.update((f'{k}b', v - 1) for k, v in LIT_NOTES.items())

NOTE_RE = re.compile(r'^([<>#b!\']*)(-|_|\d+|[A-G])(.*)')
LENGTH_RE = re.compile(r'(-|\.|:|\*|\d+)')
CMD_RE = re.compile(r'(amul|o|g|v|k|c)=(.*)')

NOTE = 2
REST = 3
TIE = 4
CMD = 5


class Note(NamedTuple):
    offset: int
    step: AbsStep | RelStep
    accent: int


class Event(NamedTuple):
    type: int
    length: Fraction
    value: Any

    def tie(self, length: Fraction) -> Event:
        return self._replace(length=self.length + length)


type PlayerEventValue = tuple[int, tuple[int, int], float]
type TimedEvent = tuple[Fraction, int, PlayerEventValue]


class EventTaker(Protocol):
    running: bool

    def __call__(self, until: Fraction | float) -> Iterator[TimedEvent]: ...


class Player(Protocol):
    def note_on(self, channel: int, note: int, volume: float) -> None: ...

    def note_off(self, channel: int, note: int) -> None: ...


class Bar(list[Event]):
    def unwrap(self, ctx: ChainMap) -> Iterator[Event]:
        bar_length = sum(it.length for it in self if it.length)
        factor = ctx.tsig / bar_length
        for it in self:
            if it.length:
                it = it._replace(length=it.length * factor)
            yield it


class Line(list[Bar]):
    def unwrap(self, ctx: ChainMap) -> list[Event]:
        result: list[Event] = []
        for bar in self:
            for e in bar.unwrap(ctx):
                if e.type == TIE:
                    result[-1] = result[-1].tie(e.length)
                else:
                    result.append(e)
        return result


def make_context(**kwargs: Any) -> ChainMap:
    kwargs.setdefault('channel', 0)
    kwargs.setdefault('octave', 3)
    kwargs.setdefault('bpm', 120)
    kwargs.setdefault('tsig', F(4, 4))
    kwargs.setdefault('key', tonator.Scales.major)
    kwargs.setdefault('volume', 80)
    kwargs.setdefault('accmul', 1.1)
    kwargs.setdefault('gate', 100)
    return ChainMap(None, kwargs)


class ChainMap(dict[str, Any]):
    parent: ChainMap | None
    channel: int
    octave: int
    bpm: int
    tsig: Fraction
    key: tonator.Scale
    volume: int
    accmul: float
    gate: int
    __getattr__ = dict.__getitem__

    def __init__(self, parent: ChainMap | None, data: dict[str, Any]) -> None:
        self.parent = parent
        super().__init__(data)

    def __missing__(self, key: str) -> Any:
        if not self.parent:
            raise KeyError(key)
        return self.parent[key]

    def child(self) -> ChainMap:
        return ChainMap(self, {})


def get_key(name: str) -> tonator.Scale:
    ((name, salias),) = re.findall('([A-G][#b]?)([m]?)', name)
    scale = {'': tonator.Scales.major, 'm': tonator.Scales.minor}[salias]
    return scale.to(OFFSETS[name])


@lru_cache(None)
def parse_length(length: str) -> Fraction:
    k = F(1)
    pending = None
    for it in LENGTH_RE.findall(length):
        if it == '.':
            if pending:
                k *= pending
                pending = None
            k *= F(3, 2)
        elif it in '-_':
            if pending:
                k *= pending
                pending = None
            k += F(1)
        elif it == '*':
            if pending:
                k *= pending
                pending = None
            pending = F(2)
        elif it == ':':
            if pending:
                k *= pending
                pending = None
            pending = F(1, 2)
        else:
            if pending is None:
                k = F(1, int(it))
            elif pending < 1:
                pending = F(1, int(it))
            else:
                pending = F(int(it))

    if pending:
        k *= pending
    return k


@lru_cache(None)
def parse_cmd(cmd: str, value: str) -> Callable[[ChainMap], None]:
    key: str
    parsed: Any
    if cmd == 'o':
        key = 'octave'
        parsed = int(value)
    elif cmd == 'g':
        key = 'gate'
        parsed = int(value)
    elif cmd == 'v':
        key = 'volume'
        parsed = int(value)
    elif cmd == 'c':
        key = 'channel'
        parsed = int(value)
    elif cmd == 'amul':
        key = 'accmul'
        parsed = float(value)
    elif cmd == 'k':
        key = 'key'
        parsed = get_key(value)
    else:
        raise ValueError(f'unknown command: {cmd}')

    def do_cmd(ctx: ChainMap) -> None:
        ctx[key] = parsed

    return do_cmd


def sym_inc_dec(value: str, sinc: str, sdec: str) -> tuple[int, str]:
    result = value.count(sinc) - value.count(sdec)
    return result, value.replace(sinc, '').replace(sdec, '')


class AbsStep(int):
    def resolve(self, scale: tonator.Scale) -> int:
        return self


class RelStep(int):
    def resolve(self, scale: tonator.Scale) -> int:
        soct, step = divmod(self - 1, 7)
        return scale[step + 1].value + soct * 12


def parse_bar(line: str) -> Bar:
    result = Bar()

    parts = line.split()
    for p in parts:
        m = NOTE_RE.match(p)
        cmd = CMD_RE.match(p)
        if m:
            o, s, rest = m.group(1, 2, 3)
            off = sym_inc_dec(o, '>', '<')[0] * 12
            aoff = sym_inc_dec(rest, '#', 'b')[0]
            accent = sym_inc_dec(o, '!', "'")[0]
            l = parse_length(rest)
            if s == '-':
                e = Event(TIE, l, None)
            elif s == '_':
                e = Event(REST, l, None)
            elif s in LIT_NOTES:
                e = Event(NOTE, l, Note(off + aoff, AbsStep(LIT_NOTES[s]), accent))
            else:
                e = Event(NOTE, l, Note(off + aoff, RelStep(int(s)), accent))
            result.append(e)
        elif cmd:
            result.append(Event(CMD, F(0), parse_cmd(*cmd.group(1, 2))))

    return result


def parse_line(line: str) -> Line:
    parts = line.strip(' |').split('|')
    return Line([parse_bar(it) for it in parts])


class EventList(list[TimedEvent]):
    def __init__(self, data: Iterable[TimedEvent], duration: Fraction) -> None:
        super().__init__(data)
        self.duration = duration

    def loop(self) -> Iterator[TimedEvent]:
        start = F(0)
        while True:
            for it in self:
                yield (it[0] + start,) + it[1:]
            start += self.duration


NOTE_ON = 20
NOTE_OFF = 10


def eval_events(ctx: ChainMap, events: Iterable[Event]) -> EventList:
    pos = F(0)
    result: list[TimedEvent] = []
    ctx = ctx.child()
    for ev in events:
        if ev.type == NOTE:
            note = ctx.octave, ev.value.offset + ev.value.step.resolve(ctx.key)
            result.append(
                (pos, NOTE_ON, (ctx.channel, note, ctx.volume * (ctx.accmul**ev.value.accent)))
            )
            result.append((pos + ev.length * F(ctx.gate, 100), NOTE_OFF, (ctx.channel, note, 0)))
        elif ev.type == CMD:
            ev.value(ctx)
        pos += ev.length
    return EventList(result, pos)


def make_events(line: str, **kwargs: Any) -> EventList:
    ctx = make_context(**kwargs)
    l = parse_line(line)
    events = l.unwrap(ctx)
    return eval_events(ctx, events)


def mix_events(event_lists: list[EventList]) -> EventList:
    result = EventList([], F(0))
    for it in event_lists:
        result.extend(it)

    result.sort()
    result.duration = max(it.duration for it in event_lists)
    return result


def take_until(loop: Iterable[TimedEvent]) -> EventTaker:
    last: TimedEvent | None = None
    loop = iter(loop)

    def take(until: Fraction | float) -> Iterator[TimedEvent]:
        nonlocal last
        if last is not None:
            if last[0] > until:
                return
            items: Iterable[TimedEvent] = itertools.chain([last], loop)
        else:
            items = loop
        for last in items:
            if last[0] <= until:
                yield last
            else:
                break
        take.running = False  # type: ignore[attr-defined]

    take.running = True  # type: ignore[attr-defined]
    return cast(EventTaker, take)


def player_event_adapter(
    freq: int,
    bufsize: int,
) -> Callable[[Player, EventTaker, float], None]:
    pos: Fraction | float = F(0)
    tmul = F(freq) / bufsize * 60 * 4

    def step(player: Player, taker: EventTaker, tempo: float) -> None:
        nonlocal pos, tmul
        for _, etype, evalue in taker(pos):
            if etype == NOTE_ON:
                ch, (o, offset), volume = evalue
                note = 12 + o * 12 + offset
                player.note_on(ch, note, volume / 100)
            elif etype == NOTE_OFF:
                ch, (o, offset), _ = evalue
                note = 12 + o * 12 + offset
                player.note_off(ch, note)

        pos += int(tempo) / tmul

    return step


def play_midi(events: Iterable[Any]) -> None:
    import heapq
    import signal

    import rtmidi  # type: ignore[import-not-found]
    from rtmidi.midiconstants import (  # type: ignore[import-not-found]
        ALL_NOTES_OFF,
        ALL_SOUND_OFF,
        CONTROL_CHANGE,
    )

    def stop_play(*args: Any) -> None:
        flag[0] = False

    signal.signal(15, stop_play)

    o = rtmidi.MidiOut()
    o.open_port(1)

    events = list(events)
    heapq.heapify(events)

    start = time.monotonic()
    flag = [True]
    while flag[0] and events:
        now = time.monotonic()
        nt = heapq.heappop(events)
        if now - start < nt[0]:
            time.sleep(nt[0] - (now - start))
        print(nt[1])
        o.send_message(nt[1])

    o.send_message([CONTROL_CHANGE, ALL_NOTES_OFF, 0])
    o.send_message([CONTROL_CHANGE, ALL_SOUND_OFF, 0])
