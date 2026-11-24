from __future__ import annotations

import ctypes
from dataclasses import replace

import cairo
import pytest
import sdl2

from pysound.sui.backend_sdl2 import SdlApplication
from pysound.sui.events import Event, EventDispatcher, EventMask, EventType, KeyEvent, PointerEvent
from pysound.sui.layout import Align, Auto, CellPlacement, Dynamic, Fixed, GridLayout
from pysound.sui.styles import LIGHT_PALETTE, LIGHT_THEME, Theme, hex_color
from pysound.sui.types import Padding, Rect
from pysound.sui.widgets import Button, Label, RootWidget
from pysound.sui.widgets.grid import Cell, Grid, HStack


def test_label_size_is_cached_until_text_changes() -> None:
    label = Label('one')
    label._apply_theme(LIGHT_THEME)
    first = label.size
    assert label.size is first

    label.text = 'a longer label'

    assert label.size is not first
    assert label.size[0] > first[0]


@pytest.mark.parametrize('height', [None, 24])
def test_label_with_set_width_does_not_invalidate_layout(height: int | None) -> None:
    label = Label('9', width=80, height=height)
    parent = RootWidget()
    parent._adopt(label)
    label._apply_theme(LIGHT_THEME)
    before = label.size
    parent.layout_dirty = False

    label.text = '10000000000000000'

    assert label.text == '10000000000000000'
    assert label.size == before
    assert label.size[0] == 80
    if height is None:
        assert label.size[1] > 0
    else:
        assert label.size[1] == height
    assert not parent.layout_dirty


def test_label_with_set_height_invalidates_layout_when_width_changes() -> None:
    label = Label('9', height=24)
    parent = RootWidget()
    parent._adopt(label)
    label._apply_theme(LIGHT_THEME)
    before = label.size
    parent.layout_dirty = False

    label.text = '100000'

    assert label.size[0] > before[0]
    assert label.size[1] == before[1] == 24
    assert parent.layout_dirty


@pytest.mark.parametrize('widget_type', [Label, Button])
def test_text_invalidates_layout_only_when_size_changes(widget_type: type[Label | Button]) -> None:
    widget = widget_type('1', style={'font': {'family': 'monospace'}})
    parent = RootWidget()
    parent._adopt(widget)
    widget._apply_theme(LIGHT_THEME)
    before = widget.size
    parent.layout_dirty = False

    widget.text = '2'

    assert widget.text == '2'
    assert widget.size == before
    assert not parent.layout_dirty

    widget.text = '2000'

    assert widget.size[0] > before[0]
    assert parent.layout_dirty


def test_label_text_invalidates_grid_size() -> None:
    label = Label('one')
    row = Grid(Cell(label), columns=[Auto()], rows=[Auto()])
    parent = RootWidget()
    parent._adopt(row)
    row._apply_theme(LIGHT_THEME)
    parent.layout_dirty = False
    before = row.size
    assert row.size is before

    label.text = 'a longer label'

    assert parent.layout_dirty
    assert row.size[0] > before[0]


def test_grid_layout_measures_and_arranges_without_widgets() -> None:
    layout = GridLayout((Fixed(20), Auto(), Dynamic()), (Auto(),), column_gap=2)
    cells = [
        (CellPlacement(column_span=2), (40, 10)),
        (CellPlacement(column=2, horizontal=Align.CENTER), (10, 10)),
    ]

    assert layout.measure(cells) == (52, 10)
    rects, overflow = layout.arrange(cells, 72, 10)
    assert rects == [Rect(0, 0, 40, 10), Rect(52, 0, 10, 10)]
    assert overflow == (0, 0)
    assert layout.arrange(cells, 35, 8)[1] == (7, 2)


def test_padding_parse_uses_css_order() -> None:
    assert Padding.parse(1) == Padding(1, 1, 1, 1)
    assert Padding.parse((1,)) == Padding(1, 1, 1, 1)
    assert Padding.parse((1, 2)) == Padding(1, 2, 1, 2)
    assert Padding.parse((1, 2, 3)) == Padding(1, 2, 3, 2)
    assert Padding.parse((1, 2, 3, 4)) == Padding(1, 2, 3, 4)


def test_button_padding_override_is_coerced() -> None:
    button = Button('Pad', style={'padding': (1, 2, 3, 4)})

    button._apply_theme(LIGHT_THEME)

    assert button.style.padding == Padding(1, 2, 3, 4)


def test_container_adopts_children_once() -> None:
    label = Label('child')
    row = HStack(label)

    assert label.parent is row
    with pytest.raises(ValueError, match='already has a parent'):
        HStack(label)


def test_grid_lays_out_and_dispatches_button_action() -> None:
    parent = RootWidget()
    activations: list[Button] = []

    def activate(source: Button) -> None:
        activations.append(source)

    button = Button('Press', action=activate)
    root = Grid(
        Cell(button, horizontal=Align.START, vertical=Align.START),
        columns=[Auto()],
        rows=[Auto()],
    )
    parent._adopt(root)
    root._apply_theme(LIGHT_THEME)
    root.layout(Rect(0, 0, 200, 100))
    dispatcher = EventDispatcher(root)

    dispatcher.dispatch(PointerEvent(EventType.POINTER_MOVE, 5, 5, 5, 5))
    dispatcher.dispatch(PointerEvent(EventType.POINTER_DOWN, 5, 5, 5, 5, 1))

    assert dispatcher.focused is button
    assert dispatcher.captured is button
    assert button.pressed

    dispatcher.dispatch(PointerEvent(EventType.POINTER_UP, 5, 5, 5, 5, 1))

    assert activations == [button]
    assert dispatcher.captured is None
    assert button.hovered
    assert not button.pressed

    dispatcher.dispatch(KeyEvent(EventType.KEY_DOWN, 32))
    assert activations == [button]
    dispatcher.dispatch(KeyEvent(EventType.KEY_UP, 32))

    assert activations == [button, button]


def test_button_can_activate_without_an_action() -> None:
    button = Button('No action')
    RootWidget()._adopt(button)
    button.layout(Rect(0, 0, 40, 40))
    dispatcher = EventDispatcher(button)

    dispatcher.dispatch(PointerEvent(EventType.POINTER_DOWN, 5, 5, 5, 5, 1))
    dispatcher.dispatch(PointerEvent(EventType.POINTER_UP, 5, 5, 5, 5, 1))

    assert dispatcher.captured is None
    assert not button.pressed


def test_pointer_move_skips_hit_testing_without_interest() -> None:
    class UninterestedGrid(Grid):
        def hit_test(self, x: float, y: float, *, mask: EventMask = EventMask.NONE) -> None:
            pytest.fail('hit test ran without hover or motion interest')

    root = UninterestedGrid(Label('decorative'), columns=[Auto()], rows=[Auto()])
    dispatcher = EventDispatcher(root)

    assert not dispatcher.dispatch(PointerEvent(EventType.POINTER_MOVE, 5, 5, 5, 5))
    assert (dispatcher.pointer_x, dispatcher.pointer_y) == (5, 5)


def test_hover_and_motion_have_separate_targets() -> None:
    seen: list[tuple[str, EventType, bool]] = []

    class HoverButton(Button):
        def handle_event(self, event: Event) -> bool:
            assert isinstance(event, PointerEvent)
            seen.append(('button', event.type, self.hovered))
            return False

    class MotionLabel(Label):
        event_mask = EventMask.POINTER_MOVE

        def handle_event(self, event: Event) -> bool:
            assert isinstance(event, PointerEvent)
            seen.append(('motion', event.type, self.hovered))
            return False

    class PlainLabel(Label):
        def hit_test(self, x: float, y: float, *, mask: EventMask = EventMask.NONE) -> None:
            pytest.fail('hit test visited a branch without matching interest')

    class MotionGrid(Grid):
        event_mask = EventMask.POINTER_MOVE

        def handle_event(self, event: Event) -> bool:
            assert isinstance(event, PointerEvent)
            seen.append(('root', event.type, self.hovered))
            return True

    button = HoverButton('Hover')
    root = MotionGrid(
        Cell(button),
        Cell(HStack(MotionLabel('motion'))),
        Cell(HStack(PlainLabel('plain'))),
        columns=[Fixed(100)],
        rows=[Fixed(30)],
    )
    parent = RootWidget()
    parent._adopt(root)
    root._apply_theme(LIGHT_THEME)
    root.layout(Rect(0, 0, 100, 30))
    dispatcher = EventDispatcher(root)

    assert dispatcher.dispatch(PointerEvent(EventType.POINTER_MOVE, 5, 5, 5, 5))
    assert dispatcher.hovered is button
    assert parent.pending_damage == [Rect(0, 0, 100, 30)]
    assert seen == [
        ('button', EventType.POINTER_ENTER, True),
        ('motion', EventType.POINTER_MOVE, False),
        ('root', EventType.POINTER_MOVE, False),
    ]

    dispatcher.pointer_leave()
    assert not button.hovered
    assert dispatcher.hovered is None
    assert seen[-1] == ('button', EventType.POINTER_LEAVE, False)


@pytest.mark.parametrize('zoom', [None, '1.5', 'invalid', '0', 'nan'])
def test_sdl_default_scale(monkeypatch: pytest.MonkeyPatch, zoom: str | None) -> None:
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    if zoom is None:
        monkeypatch.delenv('SUI_ZOOM', raising=False)
    else:
        monkeypatch.setenv('SUI_ZOOM', zoom)

    app = SdlApplication()
    try:
        override = app.create_window('Explicit scale', (50, 30), scale=1.0)
        assert override.surface.get_width() == 50
        if zoom not in (None, '1.5'):
            with pytest.raises(ValueError, match='SUI_ZOOM'):
                app.create_window('Default scale', (50, 30))
        else:
            window = app.create_window('Default scale', (50, 30))
            assert window.size == (50, 30)
            assert window.surface.get_width() == (50 if zoom is None else 75)
    finally:
        app.close()


def test_sdl_updates_layout_before_next_input_and_render(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    app = SdlApplication()
    try:
        activations: list[Button] = []

        def activate(button: Button) -> None:
            activations.append(button)
            button.text = 'A much wider button'

        button = Button('Go', action=activate)
        root = HStack(Cell(button, horizontal=Align.START))
        window = app.create_window('Layout test', (400, 100))
        window.set_root(root)
        old_width = button.bounds.width

        # The second click is outside the old bounds, but inside the new bounds.
        for x in (5, int(old_width) + 5):
            for event_type in (sdl2.SDL_MOUSEBUTTONDOWN, sdl2.SDL_MOUSEBUTTONUP):
                event = sdl2.SDL_Event()
                event.button.type = event_type
                event.button.windowID = window.window_id
                event.button.button = sdl2.SDL_BUTTON_LEFT
                event.button.x, event.button.y = x, 5
                assert sdl2.SDL_PushEvent(ctypes.byref(event)) == 1

        assert window in app.poll_events()
        assert activations == [button, button]
        grown_width = button.bounds.width
        assert grown_width > old_width

        button.text = 'Go'
        assert button.bounds.width == grown_width
        window.render()
        assert button.bounds.width == old_width
    finally:
        app.close()


def test_sdl_partial_paint_ignores_handled_events(monkeypatch: pytest.MonkeyPatch) -> None:
    class RecordingLabel(Label):
        def __init__(self, text: str) -> None:
            super().__init__(text, width=40, height=20)
            self.paints: list[Rect] = []

        def handle_event(self, event: Event) -> bool:
            return True

        def draw(self, context: cairo.Context[cairo.ImageSurface], damage: Rect) -> None:
            self.paints.append(damage)
            super().draw(context, damage)

    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    app = SdlApplication()
    try:
        left, right = RecordingLabel('old'), RecordingLabel('right')
        root = HStack(left, right, gap=10, padding=5)
        window = app.create_window('Damage test', (150, 60))
        window.set_root(root)
        app.poll_events()
        assert window.render()
        left.paints.clear()
        right.paints.clear()

        event = sdl2.SDL_Event()
        event.motion.type = sdl2.SDL_MOUSEMOTION
        event.motion.windowID = window.window_id
        event.motion.x, event.motion.y = 55, 6
        assert sdl2.SDL_PushEvent(ctypes.byref(event)) == 1
        assert window not in app.poll_events()
        assert not window.render()

        left.text = 'new'
        assert window.render()
        assert left.paints == [Rect(0, 0, 40, 20)]
        assert right.paints == []
        incremental = bytes(window.surface.get_data())
        window.layout()
        assert window.render()
        assert bytes(window.surface.get_data()) == incremental
    finally:
        app.close()


def test_sdl_combines_damage_at_paint_after_clipping(monkeypatch: pytest.MonkeyPatch) -> None:
    class RecordingLabel(Label):
        def draw(self, context: cairo.Context[cairo.ImageSurface], damage: Rect) -> None:
            paints.append(damage)

    paints: list[Rect] = []
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    app = SdlApplication()
    try:
        root = RecordingLabel('')
        window = app.create_window('Damage test', (50, 30), scale=1.5)
        window.set_root(root)
        assert window.render()
        paints.clear()

        offscreen = Rect(60, 0, 2, 2)
        root.invalidate_paint(offscreen)
        assert not window.render()
        assert paints == []

        for x in range(0, 20, 4):
            root.invalidate_paint(Rect(x, 0, 2, 2))
        root.invalidate_paint(offscreen)
        assert window.render()
        assert paints == [Rect(x, 0, 2, 2) for x in range(0, 20, 4)]
        paints.clear()

        for x in range(0, 24, 4):
            root.invalidate_paint(Rect(x, 0, 2, 2))
        assert window.render()
        assert paints == [Rect(0, 0, 22, 2)]
    finally:
        app.close()


@pytest.mark.parametrize('enabled', [False, True])
def test_sdl_damage_overlay_uses_device_pixels(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    outlines: list[tuple[int, int, int, int]] = []
    draw_rect = sdl2.SDL_RenderDrawRect

    def record_outline(renderer: object, rect_ptr: object) -> int:
        rect = ctypes.cast(rect_ptr, ctypes.POINTER(sdl2.SDL_Rect)).contents
        outlines.append((rect.x, rect.y, rect.w, rect.h))
        return int(draw_rect(renderer, rect_ptr))

    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    if enabled:
        monkeypatch.setenv('SUI_DEBUG_DAMAGE', '1')
    else:
        monkeypatch.delenv('SUI_DEBUG_DAMAGE', raising=False)
    monkeypatch.setattr(sdl2, 'SDL_RenderDrawRect', record_outline)
    app = SdlApplication()
    try:
        root = Label('')
        window = app.create_window('Overlay test', (50, 30), scale=1.5)
        window.set_root(root)
        assert window.render()
        assert outlines == ([(0, 0, 75, 45)] if enabled else [])
        outlines.clear()
        pixels = bytes(window.surface.get_data())

        root.invalidate_paint(Rect(-1, 1, 4, 2))
        assert window.render()
        assert outlines == ([(0, 1, 5, 4)] if enabled else [])
        assert bytes(window.surface.get_data()) == pixels
    finally:
        app.close()


def test_hex_color_supports_opacity() -> None:
    assert hex_color('#33669980') == pytest.approx((0.2, 0.4, 0.6, 128 / 255))


def test_local_style_override_resolves_to_concrete_color() -> None:
    default = Label('default')
    overridden = Label('overridden', style={'fg': 'secondary'})

    default._apply_theme(LIGHT_THEME)
    overridden._apply_theme(LIGHT_THEME)

    assert default.style.fg == LIGHT_PALETTE['base_content']
    assert overridden.style.fg == LIGHT_PALETTE['secondary']


def test_theme_change_invalidates_size() -> None:
    label = Label('large')
    label._apply_theme(LIGHT_THEME)
    original_size = label.size
    large_font = replace(LIGHT_THEME.label.font, size=20)
    large_theme = replace(LIGHT_THEME, label=replace(LIGHT_THEME.label, font=large_font))

    label._apply_theme(large_theme)

    assert label.style.font.size == 20
    assert label.size is not original_size
    assert label.size[1] > original_size[1]


def test_container_theme_override_propagates_through_iter_children() -> None:
    palette = dict(LIGHT_PALETTE)
    palette['base_content'] = hex_color('#7f1d1d')
    theme = replace(LIGHT_THEME, palette=palette)
    label = Label('themed')
    root = HStack(label, theme=theme)

    root._apply_theme(LIGHT_THEME)

    assert label.theme is theme
    assert label.style.fg == palette['base_content']


def test_unknown_style_property_is_rejected_during_theme_application() -> None:
    label = Label('broken', style={'wat': True})

    with pytest.raises(TypeError, match='unknown style properties: wat'):
        label._apply_theme(LIGHT_THEME)


def test_theme_type_uses_semantic_style_definitions() -> None:
    theme: Theme = LIGHT_THEME

    assert theme.label.fg == 'base_content'
    assert theme.button.normal.bg == 'accent'
