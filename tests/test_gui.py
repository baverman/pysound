from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path

import pytest

from pysound import InputState, sdl3
from pysound.gui.app import App
from pysound.gui.controls import Scale, VScale, field, pow2
from pysound.gui.widgets import format_si
from pysound.keys import Scancode
from pysound.sdl3 import ffi
from pysound.sui.widgets.grid import Grid
from pysound.sui.widgets.knob import Knob
from pysound.sui.widgets.segmented import SegmentedSelector
from pysound.sui.widgets.slider import Slider


@pytest.mark.parametrize(
    ('value', 'expected'),
    [
        (0, '0'),
        (0.0001234, '123µ'),
        (-0.012345, '-12.3m'),
        (0.9995, '1'),
        (1.2345, '1.23'),
        (999.4, '999'),
        (999.5, '1k'),
        (-999500, '-1M'),
        (12345, '12.3k'),
    ],
)
def test_format_si(value: float, expected: str) -> None:
    assert format_si(value) == expected


@dataclass
class Inner:
    level: float = field(0.5, range=(0, 1), widget=VScale)
    mode: int = field(1, choices=('first', 'second', 'third'))


@dataclass
class Controls:
    gain: float = field(0.5, range=(1, 0), widget=Scale)
    inner: Inner = dataclass_field(default_factory=Inner)


@dataclass
class NestedRows:
    volume: float = field(1.0, range=(0, 1), nl=True)
    reverb: float = field(0.1, range=(0, 1))
    decay: float = field(0.9, range=(0, 1))


@dataclass
class NestedRowsControls:
    fx: NestedRows = dataclass_field(default_factory=NestedRows)


@dataclass
class RowControls:
    master_volume: float = field(0.2, range=(0, 1))
    tempo: float = field(120, range=(50, 600), nl=True)
    fx: NestedRows = dataclass_field(default_factory=NestedRows)


def _control(app: App[Controls], path: tuple[str, ...]) -> Grid:
    return app._controls[path].widget  # type: ignore[return-value]


def test_app_builds_nested_widgets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    state = Controls()
    app = App(Controls, title='test')
    app.bind(state)
    app.build()
    try:
        assert sorted(app.widgets) == ['gain', 'inner.level', 'inner.mode']
        assert app.widget('gain') is app._controls[('gain',)].widget
        assert isinstance(app.root, Grid)
    finally:
        assert app.application is not None
        app.application.close()


def test_top_level_controls_share_row_until_new_line() -> None:
    app = App(RowControls)
    app.build(Grid())

    master_volume = app._controls[('master_volume',)].widget
    tempo = app._controls[('tempo',)].widget
    row = master_volume.parent

    assert row is tempo.parent
    assert list(row.iter_children()) == [master_volume, tempo]
    assert len(list(row.parent.iter_children())) == 2


def test_nested_dataclass_new_line_uses_stacked_rows() -> None:
    app = App(NestedRowsControls)
    app.build(Grid())

    volume = app._controls[('fx', 'volume')].widget
    reverb = app._controls[('fx', 'reverb')].widget
    decay = app._controls[('fx', 'decay')].widget
    volume_row = volume.parent
    effects_row = reverb.parent

    assert effects_row is decay.parent
    assert volume_row is not effects_row
    assert volume_row.parent is effects_row.parent
    assert list(volume_row.parent.iter_children()) == [volume_row, effects_row]
    assert list(volume_row.iter_children()) == [volume]
    assert list(effects_row.iter_children()) == [reverb, decay]


def test_app_maps_state_to_widgets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    state = Controls()
    state.gain = 0.25
    app = App(Controls, title='test')
    app.bind(state)
    app.build()
    try:
        gain = list(_control(app, ('gain',)).iter_children())[-1]
        assert isinstance(gain, Slider)
        assert (gain.from_, gain.to) == (1.0, 0.0)
        assert gain.value == 0.25
        assert gain.value_label is not None
        assert gain.value_label(gain.value) == '250m'

        state.gain = 0.0
        app._load_state()
        assert gain.value == 0.0

        level = list(_control(app, ('inner', 'level')).iter_children())[-1]
        assert isinstance(level, Slider)
        assert level.orientation == 'vertical'
        assert level.value_label is not None

        mode = list(_control(app, ('inner', 'mode')).iter_children())[-1]
        assert isinstance(mode, SegmentedSelector)
        assert mode.selected == 1
    finally:
        assert app.application is not None
        app.application.close()


def test_app_writes_state_from_controls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    state = Controls()
    app = App(Controls, title='test')
    app.bind(state)
    app.build()
    try:
        gain = list(_control(app, ('gain',)).iter_children())[-1]
        assert isinstance(gain, Slider)
        gain.value = 1.0
        assert gain.action is not None
        gain.action(gain)
        assert state.gain == 1.0

        mode = list(_control(app, ('inner', 'mode')).iter_children())[-1]
        assert isinstance(mode, SegmentedSelector)
        mode.selected = 2
        assert mode.action is not None
        mode.action(mode)
        assert state.inner.mode == 2
    finally:
        assert app.application is not None
        app.application.close()


def test_app_persists_control_state(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setattr(sys, 'argv', ['/work/test1.py'])

    state = Controls(gain=0.25, inner=Inner(level=0.75, mode=2))
    app = App(Controls)
    app.bind(state)
    app.build(Grid())
    app._save_state()

    state_file = tmp_path / '.local' / 'state' / 'pysound' / 'test1.json'
    assert json.loads(state_file.read_text()) == {
        'gain': 0.25,
        'inner': {
            'level': 0.75,
            'mode': 2,
        },
    }

    restored = Controls(gain=0, inner=Inner(level=0, mode=0))
    restored_app = App(Controls)
    restored_app.bind(restored)
    restored_app.build(Grid())
    restored_app._restore_state()

    assert restored == state


def test_knob_field_uses_knob_widget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')

    @dataclass
    class Single:
        amount: float = field(250, range=(1, 1000), map=pow2)

    app = App(Single, title='test')
    app.bind(Single())
    app.build()
    try:
        knob = list(_control(app, ('amount',)).iter_children())[-1]
        assert isinstance(knob, Knob)
        assert 0 < knob.value < 1
        assert knob._format_value() == '251'
    finally:
        assert app.application is not None
        app.application.close()


def test_app_updates_keyboard_state_from_sdl_events(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')

    @dataclass
    class KeyboardControls(InputState):
        gain: float = 0.5

    state = KeyboardControls()
    app = App(KeyboardControls, title='keyboard test')
    app.bind(state)
    app.build()
    assert app.application is not None
    try:
        assert set(app.widgets) == {'gain'}
        assert not state.keys
        assert app.window is not None
        event = ffi.new('SDL_Event *')
        event.key.type = sdl3.SDL_EVENT_KEY_DOWN
        event.key.windowID = app.window.window_id
        event.key.scancode = int(Scancode.Z)
        event.key.key = ord('z')

        app.application._process_event(event)

        assert state.keys == (Scancode.Z,)

        event.window.type = sdl3.SDL_EVENT_WINDOW_FOCUS_LOST
        event.window.windowID = app.window.window_id
        app.application._process_event(event)

        assert state.keys == (Scancode.Z,)

        event.key.type = sdl3.SDL_EVENT_KEY_UP
        event.key.windowID = app.window.window_id
        event.key.scancode = int(Scancode.Z)
        event.key.key = ord('z')
        app.application._process_event(event)

        assert not state.keys
    finally:
        app.application.close()


def test_app_does_not_inject_keys_into_plain_controls(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    state = Controls()
    app = App(Controls).build()
    assert app.application is not None
    try:
        app.bind(state)
        assert not hasattr(state, 'keys')
    finally:
        app.application.close()
