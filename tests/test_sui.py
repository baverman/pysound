from __future__ import annotations

import cairo
import pytest

from pysound import sdl3
from pysound.sdl3 import ffi
from pysound.sui import Application, backend_sdl3
from pysound.sui.events import Event, EventDispatcher, EventMask, EventType, KeyEvent, PointerEvent
from pysound.sui.layout import Align, align
from pysound.sui.oklab import shift_lightness
from pysound.sui.styles import LIGHT
from pysound.sui.theme import Theme, hex_color
from pysound.sui.types import Padding, Rect
from pysound.sui.widgets import Button, Label, RootWidget
from pysound.sui.widgets.grid import Cell, Grid, HStack

LIGHT_THEME = Theme(LIGHT)


def _style_test_theme(*, content_color: str = '#123456') -> Theme:
    return Theme(
        {
            'root': {
                'color_content': content_color,
                'color_secondary': '#654321',
                'color_accent': '#2468ac',
                'shade_hovered': 5,
                'transform_hovered': [
                    ['darker', {'ref': 'shade_hovered'}],
                ],
            },
            'body': {
                'bg': '#00000000',
                'border': {'radius': 0, 'width': 0, 'color': '#00000000'},
                'padding': 0,
                'content': {
                    'color': {'ref': 'color_content'},
                    'font': {'family': 'monospace', 'size': 12, 'weight': 400},
                },
            },
            'label': {'extends': ['body']},
            'button': {
                'extends': ['body'],
                'bg': {'ref': 'color_accent'},
                'border': {
                    'radius': 2,
                    'width': 1,
                    'color': {'ref': 'bg', 'pipe': [['darker', 3]]},
                },
            },
            'button:hovered': {
                'extends': ['button'],
                'bg': {
                    'ref': 'color_accent',
                    'pipe': [{'ref': 'transform_hovered'}],
                },
            },
            'button:pressed': {'extends': ['button']},
            'button:disabled': {'extends': ['button']},
        }
    )


STYLE_TEST_THEME = _style_test_theme()


def test_label_size_is_cached_until_text_changes() -> None:
    label = Label('one')
    RootWidget()._adopt(label)
    label.set_theme(LIGHT_THEME)
    first = label.size
    assert label.size is first

    label.text = 'a longer label'

    assert label.size is not first
    assert label.size[0] > first[0]


@pytest.mark.parametrize('height', [None, 24])
def test_label_with_set_width_does_not_invalidate_layout(height: int | None) -> None:
    label = Label('9', size=(80, height))
    parent = RootWidget()
    parent._adopt(label)
    label.set_theme(LIGHT_THEME)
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
    label = Label('9', size=(None, 24))
    parent = RootWidget()
    parent._adopt(label)
    label.set_theme(LIGHT_THEME)
    before = label.size
    parent.layout_dirty = False

    label.text = '100000'

    assert label.size[0] > before[0]
    assert label.size[1] == before[1] == 24
    assert parent.layout_dirty


@pytest.mark.parametrize('widget_type', [Label, Button])
def test_text_invalidates_layout_only_when_size_changes(widget_type: type[Label | Button]) -> None:
    widget = widget_type('1', style={'content': {'font': {'family': 'monospace'}}})
    parent = RootWidget()
    parent._adopt(widget)
    widget.set_theme(LIGHT_THEME)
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
    row = Grid(label)
    parent = RootWidget()
    parent._adopt(row)
    row.set_theme(LIGHT_THEME)
    parent.layout_dirty = False
    before = row.size
    assert row.size is before

    label.text = 'a longer label'

    assert parent.layout_dirty
    assert row.size[0] > before[0]


def test_align_never_makes_bounds_smaller_than_preferred_size() -> None:
    assert align(Rect(0, 0, 30, 10), (40, 5), (Align.CENTER, Align.END)) == Rect(0, 5, 40, 5)
    assert align(Rect(0, 0, 30, 10), (20, 5), (Align.STRETCH, Align.STRETCH)) == Rect(0, 0, 30, 10)


def test_padding_parse_uses_css_order() -> None:
    assert Padding.parse(1) == Padding(1, 1, 1, 1)
    assert Padding.parse((1,)) == Padding(1, 1, 1, 1)
    assert Padding.parse((1, 2)) == Padding(1, 2, 1, 2)
    assert Padding.parse((1, 2, 3)) == Padding(1, 2, 3, 2)
    assert Padding.parse((1, 2, 3, 4)) == Padding(1, 2, 3, 4)


def test_button_padding_override_is_coerced() -> None:
    button = Button('Pad', style={'padding': (1, 2, 3, 4)})

    button.set_theme(LIGHT_THEME)

    assert button.style.padding == Padding(1, 2, 3, 4)


def test_container_adopts_children_once() -> None:
    label = Label('child')
    row = HStack(label)

    assert label.parent is row
    with pytest.raises(ValueError, match='already has a parent'):
        HStack(label)



def test_grid_flexible_tracks_stay_within_extent() -> None:
    first = HStack(minsize=(280, 0))
    second = HStack(minsize=(415, 0))
    root = Grid(
        Cell(first, align=Align.STRETCH),
        Cell(second, align=Align.STRETCH),
    )
    RootWidget()._adopt(root)
    root.set_theme(LIGHT_THEME)

    root.layout(Rect(0, 0, 695, 40))

    assert first.bounds.width == 280
    assert second.bounds.width == 415
    assert second.bounds.x + second.bounds.width == 695
    assert root.overflow[0] == 0


def test_grid_flexible_tracks_share_extra_space() -> None:
    first = HStack(minsize=(100, 0))
    second = HStack(minsize=(300, 0))
    root = Grid(
        Cell(first, align=Align.STRETCH),
        Cell(second, align=Align.STRETCH),
    )
    RootWidget()._adopt(root)
    root.set_theme(LIGHT_THEME)

    root.layout(Rect(0, 0, 600, 40))

    assert first.bounds.width == 175
    assert second.bounds.width == 425
    assert first.bounds.width + second.bounds.width == 600
    assert root.overflow[0] == 0

def test_grid_lays_out_and_dispatches_button_action() -> None:
    parent = RootWidget()
    activations: list[Button] = []

    def activate(source: Button) -> None:
        activations.append(source)

    button = Button('Press', action=activate)
    root = Grid(Cell(button, align=(Align.START, Align.START)))
    parent._adopt(root)
    root.set_theme(LIGHT_THEME)
    root.layout(Rect(0, 0, 200, 100))
    dispatcher = EventDispatcher()

    dispatcher.dispatch(root, PointerEvent(EventType.POINTER_MOVE, 5, 5, 5, 5))
    dispatcher.dispatch(root, PointerEvent(EventType.POINTER_DOWN, 5, 5, 5, 5, 1))

    assert dispatcher.focused is button
    assert dispatcher.captured is button
    assert button.pressed

    dispatcher.dispatch(root, PointerEvent(EventType.POINTER_UP, 5, 5, 5, 5, 1))

    assert activations == [button]
    assert dispatcher.captured is None
    assert button.hovered
    assert not button.pressed

    dispatcher.dispatch(root, KeyEvent(EventType.KEY_DOWN, 32))
    assert activations == [button]
    dispatcher.dispatch(root, KeyEvent(EventType.KEY_UP, 32))

    assert activations == [button, button]


def test_button_can_activate_without_an_action() -> None:
    button = Button('No action')
    RootWidget()._adopt(button)
    button.layout(Rect(0, 0, 40, 40))
    dispatcher = EventDispatcher()

    dispatcher.dispatch(button, PointerEvent(EventType.POINTER_DOWN, 5, 5, 5, 5, 1))
    dispatcher.dispatch(button, PointerEvent(EventType.POINTER_UP, 5, 5, 5, 5, 1))

    assert dispatcher.captured is None
    assert not button.pressed


def test_pointer_move_skips_hit_testing_without_interest() -> None:
    class UninterestedGrid(Grid):
        def hit_test(self, x: float, y: float, *, mask: EventMask = EventMask.NONE) -> None:
            pytest.fail('hit test ran without hover or motion interest')

    root = UninterestedGrid(Label('decorative'))
    dispatcher = EventDispatcher()

    assert not dispatcher.dispatch(root, PointerEvent(EventType.POINTER_MOVE, 5, 5, 5, 5))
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
        Cell(button, row=0, column=0, align=(Align.STRETCH, Align.STRETCH)),
        Cell(
            HStack(MotionLabel('motion')),
            row=0,
            column=0,
            align=(Align.STRETCH, Align.STRETCH),
        ),
        Cell(
            HStack(PlainLabel('plain')),
            row=0,
            column=0,
            align=(Align.STRETCH, Align.STRETCH),
        ),
    )
    parent = RootWidget()
    parent._adopt(root)
    root.set_theme(LIGHT_THEME)
    root.layout(Rect(0, 0, 100, 30))
    dispatcher = EventDispatcher()

    assert dispatcher.dispatch(root, PointerEvent(EventType.POINTER_MOVE, 5, 5, 5, 5))
    assert dispatcher.hovered is button
    assert parent.pending_damage == [Rect(0, 0, button.bounds.width, button.bounds.height)]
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

    app = Application()
    try:
        override = app.create_window('Explicit scale', Label(''), (50, 30), scale=1.0)
        assert override.surface.get_width() == 50
        if zoom not in (None, '1.5'):
            with pytest.raises(ValueError, match='SUI_ZOOM'):
                app.create_window('Default scale', Label(''), (50, 30))
        else:
            window = app.create_window('Default scale', Label(''), (50, 30))
            expected = (50, 30) if zoom is None else (75, 45)
            assert window.size == expected
            assert window.surface.get_width() == expected[0]
    finally:
        app.close()



def test_sdl_frame_includes_window_borders(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    monkeypatch.setattr(sdl3, 'SDL_GetWindowBordersSize', lambda window: (20, 5, 5, 5))
    app = backend_sdl3.Application()
    try:
        window = app.create_window('Frame test', Label(''), (50, 30))
        window.move((100, 200))
        assert window.frame == Rect(95, 180, 60, 55)

        window.move_frame((300, 400))

        assert window.position == (305, 420)
        assert window.frame == Rect(300, 400, 60, 55)
    finally:
        app.close()


def test_sdl_owner_window_closes_owned_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    monkeypatch.setattr(sdl3, 'SDL_SetWindowParent', lambda window, parent: None)
    app = backend_sdl3.Application()
    try:
        owner = app.create_window('Owner', Label(''), (100, 60))
        child = app.create_window('Child', Label(''), (50, 30), owner=owner)

        owner.close()

        assert owner.closed
        assert child.closed
        assert app._windows == {}
    finally:
        app.close()


def test_sdl_scheduled_calls_are_ordered_and_cancellable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    now = 10.0
    monkeypatch.setattr(backend_sdl3.time, 'monotonic', lambda: now)
    app = Application()
    try:
        called: list[str] = []
        cancelled = app.call_later(0.5, lambda: called.append('cancelled'))
        app.call_later(0.5, lambda: called.append('first'))
        app.call_later(0.5, lambda: called.append('second'))
        cancelled.cancel()

        assert app._next_timeout_ms() == 500
        now = 10.5
        app._run_due_callbacks()

        assert cancelled.cancelled
        assert called == ['first', 'second']
        assert app._next_timeout_ms() is None
    finally:
        app.close()


def test_sdl_recurring_calls_use_fixed_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    now = 20.0
    monkeypatch.setattr(backend_sdl3.time, 'monotonic', lambda: now)
    app = Application()
    try:
        called: list[float] = []

        def callback() -> None:
            nonlocal now
            called.append(now)
            now += 0.25

        call = app.call_every(1.0, callback)
        now = 21.0
        app._run_due_callbacks()

        assert called == [21.0]
        assert app._next_timeout_ms() == 1000

        now = 22.25
        app._run_due_callbacks()
        call.cancel()
        assert called == [21.0, 22.25]
        assert app._next_timeout_ms() is None
    finally:
        app.close()


def test_sdl_callbacks_scheduled_by_callback_wait_for_next_iteration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    monkeypatch.setattr(backend_sdl3.time, 'monotonic', lambda: 30.0)
    app = Application()
    try:
        called: list[str] = []

        def first() -> None:
            called.append('first')
            app.call_later(0, lambda: called.append('second'))

        app.call_later(0, first)
        app._run_due_callbacks()
        assert called == ['first']

        app._run_due_callbacks()
        assert called == ['first', 'second']
    finally:
        app.close()


def test_sdl_run_executes_due_callback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    monkeypatch.setattr(backend_sdl3.time, 'monotonic', lambda: 40.0)
    app = Application()
    window = app.create_window('Scheduler test', Label(''), (50, 30))
    app.call_later(0, window.close)

    app.run()

    assert window.closed


def test_sdl_create_window_shows_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    app = Application()
    try:
        window = app.create_window('Shown', Label(''), (50, 30))

        assert window.shown
        assert not window.render()
    finally:
        app.close()


def test_sdl_create_window_can_defer_showing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    app = Application()
    try:
        window = app.create_window('Hidden', Label(''), (50, 30), show=False)
        assert not window.shown
        assert window.render()

        window.show()

        assert window.shown
    finally:
        app.close()


def test_sdl_window_close_request_can_be_cancelled(monkeypatch: pytest.MonkeyPatch) -> None:
    class CloseHandler(Label):
        def __init__(self) -> None:
            super().__init__('Close handler')
            self.prevent_close = True
            self.close_requests = 0

        def handle_event(self, event: Event) -> bool:
            if event.type is EventType.WINDOW_CLOSE:
                self.close_requests += 1
                if self.prevent_close:
                    event.prevent_default()
            return False

    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    app = backend_sdl3.Application()
    try:
        root = CloseHandler()
        window = app.create_window('Close test', root, (50, 30))
        event = ffi.new('SDL_Event *')
        event.window.type = sdl3.SDL_EVENT_WINDOW_CLOSE_REQUESTED
        event.window.windowID = window.window_id

        app._dispatch(window, event)
        assert root.close_requests == 1
        assert not window.closed

        root.prevent_close = False
        app._dispatch(window, event)
        assert root.close_requests == 2
        assert window.closed
    finally:
        app.close()


def test_sdl_updates_layout_before_next_input_and_render(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    app = backend_sdl3.Application()
    try:
        activations: list[Button] = []

        def activate(button: Button) -> None:
            activations.append(button)
            button.text = 'A much wider button'

        button = Button('Go', action=activate)
        root = HStack(Cell(button, align=Align.START))
        window = app.create_window('Layout test', root, (400, 100))
        old_width = button.bounds.width

        # The second click is outside the old bounds, but inside the new bounds.
        for x in (5, int(old_width) + 5):
            for event_type in (sdl3.SDL_EVENT_MOUSE_BUTTON_DOWN, sdl3.SDL_EVENT_MOUSE_BUTTON_UP):
                event = ffi.new('SDL_Event *')
                event.button.type = event_type
                event.button.windowID = window.window_id
                event.button.button = sdl3.SDL_BUTTON_LEFT
                event.button.x, event.button.y = x, 5
                sdl3.SDL_PushEvent(event)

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


def test_sdl_resize_updates_layout_and_repaints_entire_surface(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    paints: list[Rect] = []

    class RecordingLabel(Label):
        def draw(self, context: cairo.Context, damage: Rect) -> None:
            paints.append(damage)

    app = Application()
    try:
        root = RecordingLabel('')
        window = app.create_window('Resize', root, (100, 60), scale=1.5, show=False)
        assert window.render()
        for width, height in [(180, 90), (80, 40)]:
            paints.clear()
            window.resize((width * 1.5, height * 1.5))
            assert window.render()
            assert root.bounds == Rect(0, 0, width, height)
            assert paints == [root.bounds]
            assert not window.render()
    finally:
        app.close()


def test_sdl_partial_paint_ignores_handled_events(monkeypatch: pytest.MonkeyPatch) -> None:
    class RecordingLabel(Label):
        def __init__(self, text: str) -> None:
            super().__init__(text, size=(40, 20))
            self.paints: list[Rect] = []

        def handle_event(self, event: Event) -> bool:
            return True

        def draw(self, context: cairo.Context[cairo.ImageSurface], damage: Rect) -> None:
            self.paints.append(damage)
            super().draw(context, damage)

    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    app = backend_sdl3.Application()
    try:
        left, right = RecordingLabel('old'), RecordingLabel('right')
        root = HStack(left, right, gap=10, style={'padding': 5})
        window = app.create_window('Damage test', root, (150, 60), show=False)
        app.poll_events()
        assert window.render()
        left.paints.clear()
        right.paints.clear()

        event = ffi.new('SDL_Event *')
        event.motion.type = sdl3.SDL_EVENT_MOUSE_MOTION
        event.motion.windowID = window.window_id
        event.motion.x, event.motion.y = 55, 6
        sdl3.SDL_PushEvent(event)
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
    app = Application()
    try:
        root = RecordingLabel('')
        window = app.create_window('Damage test', root, (50, 30), scale=1.5, show=False)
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
def test_sdl_damage_overlay_does_not_modify_cairo_surface(
    monkeypatch: pytest.MonkeyPatch, enabled: bool
) -> None:
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    if enabled:
        monkeypatch.setenv('SUI_DEBUG_DAMAGE', '1')
    else:
        monkeypatch.delenv('SUI_DEBUG_DAMAGE', raising=False)
    app = Application()
    try:
        root = Label('')
        window = app.create_window('Overlay test', root, (50, 30), scale=1.5, show=False)
        assert window.render()
        pixels = bytes(window.surface.get_data())

        root.invalidate_paint(Rect(-1, 1, 4, 2))
        assert window.render()
        assert bytes(window.surface.get_data()) == pixels
    finally:
        app.close()


def test_hex_color_supports_opacity() -> None:
    assert hex_color('#33669980') == pytest.approx((0.2, 0.4, 0.6, 128 / 255))


def test_local_style_override_resolves_to_concrete_color() -> None:
    default = Label('default')
    overridden = Label('overridden', style={'content': {'color': {'ref': 'color_secondary'}}})

    default.set_theme(STYLE_TEST_THEME)
    overridden.set_theme(STYLE_TEST_THEME)

    assert default.style.content.color == hex_color('#123456')
    assert overridden.style.content.color == hex_color('#654321')


def test_set_theme_replaces_theme_throughout_the_subtree() -> None:
    alternate_theme = _style_test_theme(content_color='#7f1d1d')
    label = Label('themed')
    row = HStack(label)
    root = HStack(row)

    row.set_theme(alternate_theme)
    assert label.style.content.color == hex_color('#7f1d1d')

    root.set_theme(STYLE_TEST_THEME)
    assert row.theme is STYLE_TEST_THEME
    assert label.theme is STYLE_TEST_THEME
    assert label.style.content.color == hex_color('#123456')


def test_button_state_inherits_and_overrides_style() -> None:
    button = Button('Press', style={'border': {'radius': 8}, 'content': {'font': {'size': 18}}})
    button.set_theme(STYLE_TEST_THEME)

    assert button.style.bg == hex_color('#2468ac')
    assert button.hovered_style.bg == shift_lightness(button.style.bg, -0.05)
    assert button.hovered_style.border.color == shift_lightness(button.hovered_style.bg, -0.03)
    assert button.hovered_style.border.radius == 8
    assert button.hovered_style.content.font is button.style.content.font
    assert button.style.content.font.size == 18



def test_pipe_composes_referenced_transform_with_local_operations() -> None:
    styles = dict(STYLE_TEST_THEME.styles)
    styles['button:hovered'] = {
        'extends': ['button'],
        'bg': {
            'ref': 'color_accent',
            'pipe': [
                {'ref': 'transform_hovered'},
                ['lighter', 2],
            ],
        },
    }
    button = Button('Press')
    button.set_theme(Theme(styles))

    darker = shift_lightness(button.style.bg, -0.05)
    assert button.hovered_style.bg == shift_lightness(darker, 0.02)


def test_floating_widgets_share_overlay_and_restore_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    monkeypatch.delenv('SUI_DEBUG_DAMAGE', raising=False)
    app = Application()
    try:
        root = Label('', style={'bg': '#0000ff'})
        window = app.create_window('Floating', root, (80, 60), scale=1, show=False)
        assert window.render()
        assert window._overlay is None
        main = bytes(window.surface.get_data())

        def pixel(x: int, y: int) -> int:
            data = ffi.new('Uint32 *')
            dest = sdl3.SDL_CreateSurfaceFrom(1, 1, sdl3.SDL_PIXELFORMAT_ARGB8888, data, 4)
            try:
                rect = ffi.new('SDL_Rect *', (x, y, 1, 1))
                src = sdl3.SDL_GetWindowSurface(window._window)
                sdl3.SDL_BlitSurface(src, rect, dest, ffi.NULL)
                return int(data[0]) & 0xFFFFFF
            finally:
                sdl3.SDL_DestroySurface(dest)

        bottom = Label('', size=(20, 20), style={'bg': '#00ff00'})
        top = Label('', size=(20, 20), style={'bg': '#ff000080'})
        root.show_floating(bottom, 5, 5)
        root.show_floating(top, 15, 5)
        assert window.render()
        assert pixel(10, 10) == 0x00FF00
        assert pixel(20, 10) == 0x807F00
        assert pixel(30, 10) == 0x80007F
        assert root.hit_test(20, 10) is root
        overlay = window._overlay
        root.move_floating(top, 45, 5)
        assert window.render()
        assert window._overlay is overlay
        assert pixel(20, 10) == 0x00FF00
        assert pixel(30, 10) == 0x0000FF
        assert pixel(50, 10) == 0x80007F
        assert bytes(window.surface.get_data()) == main
        root.hide_floating(bottom)
        assert window.render()
        assert pixel(10, 10) == 0x0000FF
        window.resize((120, 90))
        assert window.render()
        assert pixel(50, 10) == 0x80007F
        root.hide_floating(top)
        assert window.render()
        assert pixel(50, 10) == 0x0000FF
        assert not window.render()
    finally:
        app.close()
