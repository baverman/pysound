from __future__ import annotations

import sys
from typing import Literal

import cairo
import pytest

from pysound.sui import (
    Align,
    Application,
    Frame,
    Key,
    Knob,
    Label,
    Modifier,
    Panel,
    Rect,
    SegmentedSelector,
    Slider,
    TextEntry,
)
from pysound.sui.events import (
    EventDispatcher,
    EventType,
    KeyEvent,
    PointerEvent,
    TextInputEvent,
    WindowEvent,
)
from pysound.sui.styles import LIGHT
from pysound.sui.theme import Theme, hex_color
from pysound.sui.widget_demo import make_widget_panel
from pysound.sui.widgets import RootWidget

LIGHT_THEME = Theme(LIGHT)


def test_frame_wraps_content_and_resolves_its_own_style() -> None:
    theme = Theme(
        dict(LIGHT, root=dict(LIGHT['root'], color_accent='#2468ac'))
    )
    child = Label('Content', size=(None, 20))
    frame = Frame(child, style={'padding': 5, 'bg': {'ref': 'color_accent'}})
    RootWidget()._adopt(frame)
    frame.set_theme(theme)
    before = frame.size

    assert tuple(frame.iter_children()) == (child,)
    assert frame.style.bg == hex_color('#2468ac')
    assert before[0] == child.size[0] + 10
    frame.layout(Rect(0, 0, 120, 60))
    assert child.bounds.x == 5
    assert child.bounds.width == child.size[0]
    assert frame.hit_test(6, child.bounds.y + 1) is child
    assert frame.hit_test(2, 2) is frame

    child.text = 'A much longer content label'
    assert frame.size[0] > before[0]


def test_frame_label_adds_internal_title_row() -> None:
    children = [Label('Content'), Label('Content')]
    plain = Frame(children[0])
    labeled = Frame(children[1], label='A label much wider than the frame')
    for frame in (plain, labeled):
        frame.set_theme(LIGHT_THEME)
        frame.layout(Rect(0, 0, *frame.size))

    assert labeled.size[0] > plain.size[0]
    assert labeled.size[1] > plain.size[1]
    assert children[1].bounds.y > children[0].bounds.y
    assert (children[1].bounds.width, children[1].bounds.height) == children[0].size


def _focused_entry(text: str = '') -> tuple[TextEntry, EventDispatcher]:
    entry = TextEntry(text)
    RootWidget()._adopt(entry)
    entry.set_theme(LIGHT_THEME)
    entry.layout(Rect(0, 0, *entry.size))
    dispatcher = EventDispatcher()
    dispatcher.focused = entry
    return entry, dispatcher


def test_text_entry_inserts_moves_and_deletes_text() -> None:
    entry, dispatcher = _focused_entry('12')

    dispatcher.dispatch(entry, TextInputEvent(EventType.TEXT_INPUT, '3'))
    assert entry.text == '123'

    dispatcher.dispatch(entry, KeyEvent(EventType.KEY_DOWN, Key.LEFT))
    dispatcher.dispatch(entry, KeyEvent(EventType.KEY_DOWN, Key.BACKSPACE))
    assert entry.text == '13'
    assert entry.caret == 1

    dispatcher.dispatch(entry, KeyEvent(EventType.KEY_DOWN, Key.DELETE))
    assert entry.text == '1'


def test_text_entry_copy_cut_paste_and_select_all() -> None:
    entry, dispatcher = _focused_entry('value')
    command = Modifier.GUI if sys.platform == 'darwin' else Modifier.CTRL

    dispatcher.dispatch(entry, KeyEvent(EventType.KEY_DOWN, ord('a'), int(command)))
    assert entry.selection == (0, 5)

    dispatcher.dispatch(entry, KeyEvent(EventType.KEY_DOWN, ord('c'), int(command)))
    assert dispatcher.get_clipboard_text() == 'value'

    dispatcher.dispatch(entry, KeyEvent(EventType.KEY_DOWN, ord('x'), int(command)))
    assert entry.text == ''

    dispatcher.set_clipboard_text('new\nvalue')
    dispatcher.dispatch(entry, KeyEvent(EventType.KEY_DOWN, ord('v'), int(command)))
    assert entry.text == 'new value'


def test_text_entry_pointer_drag_selects_text() -> None:
    entry = TextEntry('value')
    RootWidget()._adopt(entry)
    entry.set_theme(LIGHT_THEME)
    entry.layout(Rect(0, 0, *entry.size))
    dispatcher = EventDispatcher()
    y = entry.bounds.height / 2

    dispatcher.dispatch(entry, PointerEvent(EventType.POINTER_DOWN, 0, y, 0, y, 1))
    dispatcher.dispatch(
        entry,
        PointerEvent(EventType.POINTER_MOVE, entry.bounds.width, y, entry.bounds.width, y),
    )
    dispatcher.dispatch(
        entry,
        PointerEvent(EventType.POINTER_UP, entry.bounds.width, y, entry.bounds.width, y, 1),
    )

    assert dispatcher.focused is entry
    assert entry.selection == (0, len(entry.text))
    assert dispatcher.captured is None


def test_panel_centers_content_in_assigned_bounds() -> None:
    child = Label('Content', size=(40, 20))
    panel = Panel(
        child,
        align=(Align.CENTER, Align.CENTER),
        style={'padding': 5},
    )
    RootWidget()._adopt(panel)
    panel.set_theme(LIGHT_THEME)

    panel.layout(Rect(0, 0, 120, 60))

    assert child.bounds == Rect(40, 20, 40, 20)


def test_draw_callers_skip_hidden_widgets(monkeypatch: pytest.MonkeyPatch) -> None:
    class RecordingLabel(Label):
        def draw(self, context: cairo.Context[cairo.ImageSurface], damage: Rect) -> None:
            drawn.append(self)
            super().draw(context, damage)

    drawn: list[Label] = []
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    app = Application()
    try:
        child = RecordingLabel('Content')
        frame = Frame(child)
        window = app.create_window('Visibility test', frame, (120, 60), scale=1, show=False)
        assert window.render()
        assert drawn == [child]

        child.visible = False
        drawn.clear()
        assert window.render()
        assert drawn == []

        child.visible = True
        frame.visible = False
        assert window.render()
        assert drawn == []
    finally:
        app.close()


def test_slider_drag_wheel_and_programmatic_update() -> None:
    changes: list[float] = []
    slider = Slider(
        size=(160, 24), to=10, step=2, action=lambda source: changes.append(source.value)
    )
    RootWidget()._adopt(slider)
    slider.set_theme(LIGHT_THEME)
    slider.value = 3.2
    assert slider.value == 4
    assert changes == []
    slider.layout(Rect(0, 0, *slider.size))
    dispatcher = EventDispatcher()

    dispatcher.dispatch(slider, PointerEvent(EventType.POINTER_DOWN, 8, 8, 8, 8, 1))
    assert dispatcher.captured is slider
    dispatcher.dispatch(slider, PointerEvent(EventType.POINTER_MOVE, 200, 8, 200, 8))
    dispatcher.dispatch(slider, PointerEvent(EventType.POINTER_UP, 200, 8, 200, 8, 1))
    dispatcher.dispatch(slider, PointerEvent(EventType.WHEEL, 80, 8, 80, 8, wheel_y=-1))

    assert dispatcher.captured is None
    assert changes == [0, 10, 8]


def test_knob_drag_and_wheel() -> None:
    changes: list[float] = []
    knob = Knob(to=10, value=2, step=1, action=lambda source: changes.append(source.value))
    RootWidget()._adopt(knob)
    knob.set_theme(LIGHT_THEME)
    knob.layout(Rect(0, 0, *knob.size))
    dispatcher = EventDispatcher()

    dispatcher.dispatch(knob, PointerEvent(EventType.POINTER_DOWN, 36, 36, 36, 36, 1))
    dispatcher.dispatch(knob, PointerEvent(EventType.POINTER_MOVE, 36, -12, 36, -12))
    dispatcher.dispatch(knob, PointerEvent(EventType.POINTER_UP, 36, -12, 36, -12, 1))
    dispatcher.dispatch(knob, PointerEvent(EventType.WHEEL, 36, 36, 36, 36, wheel_y=-1))

    assert dispatcher.captured is None
    assert changes == [6, 5]


def test_selector_reports_user_changes_only() -> None:
    changes: list[int] = []
    selector = SegmentedSelector(
        ('One', 'Two'), action=lambda source: changes.append(source.selected)
    )
    RootWidget()._adopt(selector)
    selector.set_theme(LIGHT_THEME)
    assert selector.style.padding.top > 0
    assert selector.column_gap == selector.row_gap == selector.style.gap
    assert selector.style.border.radius > 0
    selector.layout(Rect(0, 0, *selector.size))
    first = next(selector.iter_children())
    selector.selected = 1
    assert changes == []
    dispatcher = EventDispatcher()
    x, y = first.bounds.x + 1, first.bounds.y + 1
    dispatcher.dispatch(selector, PointerEvent(EventType.POINTER_DOWN, x, y, x, y, 1))
    dispatcher.dispatch(selector, PointerEvent(EventType.POINTER_UP, x, y, x, y, 1))
    assert changes == [0]


def test_unselected_segment_highlights_on_hover() -> None:
    selector = SegmentedSelector(('One', 'Two'), orientation='vertical')
    RootWidget()._adopt(selector)
    selector.set_theme(LIGHT_THEME)
    width, height = selector.size
    bounds = Rect(0, 0, width, height)
    selector.layout(bounds)
    _, unselected = selector.iter_children()
    x = int(unselected.bounds.x + 4)
    y = int(unselected.bounds.y + unselected.bounds.height / 2)
    dispatcher = EventDispatcher()

    def background_pixel() -> bytes:
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
        selector.draw(cairo.Context(surface), bounds)
        surface.flush()
        offset = y * surface.get_stride() + x * 4
        return bytes(surface.get_data()[offset : offset + 4])

    normal = background_pixel()
    dispatcher.dispatch(selector, PointerEvent(EventType.POINTER_MOVE, x, y, x, y))
    assert background_pixel() != normal
    assert selector.selected == 0

    dispatcher.pointer_leave()
    assert background_pixel() == normal


def test_widget_demo_renders(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    app = Application()
    try:
        root = make_widget_panel()
        window = app.create_window('Widget demo', root, (530, 460), scale=1.0, show=False)
        assert root.size[0] <= window.size[0]
        assert root.size[1] <= window.size[1]
        assert window.render()
    finally:
        app.close()


def test_slider_accepts_reversed_range() -> None:
    changes: list[float] = []
    slider = Slider(
        size=(160, 24),
        from_=1,
        to=0,
        step=0.25,
        action=lambda source: changes.append(source.value),
    )
    RootWidget()._adopt(slider)
    slider.set_theme(LIGHT_THEME)
    slider.value = 0.3
    assert slider.value == 0.25
    slider.layout(Rect(0, 0, *slider.size))
    dispatcher = EventDispatcher()

    dispatcher.dispatch(slider, PointerEvent(EventType.POINTER_DOWN, 8, 8, 8, 8, 1))
    dispatcher.dispatch(slider, PointerEvent(EventType.POINTER_MOVE, 200, 8, 200, 8))
    dispatcher.dispatch(slider, PointerEvent(EventType.POINTER_UP, 200, 8, 200, 8, 1))

    assert changes == [1, 0]


def test_knob_accepts_reversed_range() -> None:
    changes: list[float] = []
    knob = Knob(from_=10, to=0, value=2, step=1, action=lambda source: changes.append(source.value))
    RootWidget()._adopt(knob)
    knob.set_theme(LIGHT_THEME)
    knob.layout(Rect(0, 0, *knob.size))
    dispatcher = EventDispatcher()

    dispatcher.dispatch(knob, PointerEvent(EventType.WHEEL, 36, 36, 36, 36, wheel_y=1))

    assert knob.value == 3
    assert changes == [3]


@pytest.mark.parametrize('orientation', ['horizontal', 'vertical'])
def test_slider_floating_value_label(
    monkeypatch: pytest.MonkeyPatch, orientation: Literal['horizontal', 'vertical']
) -> None:
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    app = Application()
    try:
        slider = Slider(orientation=orientation, value_label='{:.2f}'.format)
        root = Panel(slider)
        window = app.create_window('Value', root, (250, 250), show=False)
        window.render()
        dispatcher = window.dispatcher
        x, y = slider.bounds.x + 10, slider.bounds.y + 10
        dispatcher.dispatch(root, PointerEvent(EventType.POINTER_DOWN, x, y, x, y, 1))
        assert window.render()
        (label,) = window._floating.iter_children()
        assert isinstance(label, Label)
        assert label.text == f'{slider.value:.2f}'
        before = label.bounds
        assert not before.intersection(slider.bounds)
        assert dispatcher.captured is slider
        dispatcher.dispatch(root, PointerEvent(EventType.POINTER_MOVE, 300, 300, 300, 300))
        assert window.render()
        assert label.bounds != before
        assert label.text == ('1.00' if orientation == 'horizontal' else '0.00')
        assert root.bounds.intersection(label.bounds) == label.bounds
        if orientation == 'horizontal':
            dispatcher.dispatch(root, PointerEvent(EventType.POINTER_UP, 300, 300, 300, 300, 1))
        else:
            dispatcher.dispatch(root, WindowEvent(EventType.FOCUS_LOST))
        assert window.render()
        assert window._overlay is None
        assert dispatcher.captured is None
    finally:
        app.close()
