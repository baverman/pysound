from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, Flag, IntEnum, IntFlag, auto
from typing import Any, cast


class EventType(Enum):
    POINTER_MOVE = auto()
    POINTER_DOWN = auto()
    POINTER_UP = auto()
    POINTER_ENTER = auto()
    POINTER_LEAVE = auto()
    WHEEL = auto()
    KEY_DOWN = auto()
    KEY_UP = auto()
    TEXT_INPUT = auto()
    WINDOW_RESIZE = auto()
    WINDOW_CLOSE = auto()
    FOCUS_GAINED = auto()
    FOCUS_LOST = auto()


class EventMask(Flag):
    NONE = 0
    HOVER = auto()
    POINTER_MOVE = auto()



class Key(IntEnum):
    BACKSPACE = 0x08
    RETURN = 0x0D
    ESCAPE = 0x1B
    DELETE = 0x7F
    HOME = 0x4000004A
    END = 0x4000004D
    RIGHT = 0x4000004F
    LEFT = 0x40000050


class Modifier(IntFlag):
    NONE = 0
    SHIFT = 0x0003
    CTRL = 0x00C0
    ALT = 0x0300
    GUI = 0x0C00

class Event:
    dispatcher: EventDispatcher
    target: Any
    current_target: Any
    handled: bool
    propagation_stopped: bool
    default_prevented: bool

    def handle(self) -> None:
        self.handled = True

    def stop_propagation(self) -> None:
        self.propagation_stopped = True

    def prevent_default(self) -> None:
        self.default_prevented = True

    def take_focus(self) -> None:
        self.dispatcher.focused = self.current_target

    def capture_pointer(self) -> None:
        self.dispatcher.captured = self.current_target

    def release_pointer(self) -> None:
        if self.dispatcher.captured is self.current_target:
            self.dispatcher.captured = None

    def _start(self, dispatcher: EventDispatcher, target: Any) -> None:
        self.dispatcher = dispatcher
        self.target = target
        self.current_target = target
        self.handled = False
        self.propagation_stopped = False
        self.default_prevented = False


@dataclass
class PointerEvent(Event):
    type: EventType
    x: float
    y: float
    root_x: float
    root_y: float
    button: int = 0
    wheel_x: float = 0.0
    wheel_y: float = 0.0


@dataclass
class KeyEvent(Event):
    type: EventType
    key: int
    modifiers: int = 0
    repeat: bool = False
    scancode: int = 0


@dataclass
class TextInputEvent(Event):
    type: EventType
    text: str


@dataclass
class WindowEvent(Event):
    type: EventType
    width: float = 0.0
    height: float = 0.0


class EventDispatcher:
    """Route window events through a retained widget tree."""

    def __init__(
        self,
        *,
        focus_changed: Callable[[Any | None], None] | None = None,
        clipboard_get: Callable[[], str] | None = None,
        clipboard_set: Callable[[str], None] | None = None,
    ) -> None:
        self.hovered: Any | None = None
        self._focused: Any | None = None
        self.captured: Any | None = None
        self.pressed_buttons: set[int] = set()
        self.pressed_keys: set[int] = set()
        self.pointer_x = 0.0
        self.pointer_y = 0.0
        self.focus_changed = focus_changed
        self._clipboard = ''
        self._clipboard_get = clipboard_get
        self._clipboard_set = clipboard_set

    @property
    def focused(self) -> Any | None:
        return self._focused

    @focused.setter
    def focused(self, value: Any | None) -> None:
        if value is self._focused:
            return
        previous = self._focused
        self._focused = value
        if previous is not None:
            self._deliver(previous, WindowEvent(EventType.FOCUS_LOST), bubble=False)
        if value is not None:
            self._deliver(value, WindowEvent(EventType.FOCUS_GAINED), bubble=False)
        if self.focus_changed is not None:
            self.focus_changed(value)

    def get_clipboard_text(self) -> str:
        return self._clipboard_get() if self._clipboard_get is not None else self._clipboard

    def set_clipboard_text(self, text: str) -> None:
        if self._clipboard_set is not None:
            self._clipboard_set(text)
        else:
            self._clipboard = text

    def dispatch(self, root: Any, event: Event) -> bool:
        if isinstance(event, PointerEvent):
            return self._dispatch_pointer(root, event)
        if isinstance(event, KeyEvent):
            return self._dispatch_key(root, event)
        if isinstance(event, TextInputEvent):
            return self._deliver(self.focused or root, event)
        return self._dispatch_window(root, cast(WindowEvent, event))

    def pointer_leave(self) -> None:
        self._set_hovered(None, self.pointer_x, self.pointer_y)

    def _dispatch_pointer(self, root: Any, event: PointerEvent) -> bool:
        self.pointer_x = event.root_x
        self.pointer_y = event.root_y

        if event.type is EventType.POINTER_MOVE:
            return self._dispatch_move(root, event)

        if event.type is EventType.POINTER_DOWN:
            self.pressed_buttons.add(event.button)
        elif event.type is EventType.POINTER_UP:
            self.pressed_buttons.discard(event.button)

        x, y = event.root_x, event.root_y
        target = self.captured or self._hit_test(root, x, y)
        hover_changed = False
        if self.captured is None and event.type is EventType.POINTER_DOWN:
            hover_changed = self._set_hovered(self._hit_test(root, x, y, EventMask.HOVER), x, y)

        handled = self._deliver(target, event) if target is not None else False

        if event.type is EventType.POINTER_UP and self.captured is None:
            hover = self._hit_test(root, x, y, EventMask.HOVER)
            hover_changed = self._set_hovered(hover, x, y) or hover_changed

        return handled or hover_changed

    def _hit_test(
        self, root: Any, x: float, y: float, mask: EventMask = EventMask.NONE
    ) -> Any | None:
        if mask and not root._subtree_event_mask & mask:
            return None
        return root.hit_test(x, y, mask=mask)

    def _dispatch_move(self, root: Any, event: PointerEvent) -> bool:
        x, y = event.root_x, event.root_y
        hover_changed = False
        target = self.captured
        if target is None:
            hover = self._hit_test(root, x, y, EventMask.HOVER)
            hover_changed = self._set_hovered(hover, x, y)
            target = self._hit_test(root, x, y, EventMask.POINTER_MOVE)

        handled = (
            self._deliver(target, event, mask=EventMask.POINTER_MOVE)
            if target is not None
            else False
        )
        return handled or hover_changed

    def _dispatch_key(self, root: Any, event: KeyEvent) -> bool:
        if event.type is EventType.KEY_DOWN:
            self.pressed_keys.add(event.key)
        else:
            self.pressed_keys.discard(event.key)
        return self._deliver(self.focused or root, event)

    def _dispatch_window(self, root: Any, event: WindowEvent) -> bool:
        if event.type is EventType.FOCUS_LOST:
            handled = self.focused is not None
            self.focused = None
            self.pointer_leave()
            self.captured = None
            self.pressed_buttons.clear()
            self.pressed_keys.clear()
            return handled
        if event.type is EventType.WINDOW_CLOSE:
            return self._deliver(root, event)
        return self._deliver(self.focused or root, event)

    def _set_hovered(self, target: Any | None, root_x: float, root_y: float) -> bool:
        if target is self.hovered:
            return False
        previous = self.hovered
        self.hovered = target
        if previous is not None:
            previous._set_hovered(False)
            self._deliver(
                previous,
                PointerEvent(EventType.POINTER_LEAVE, 0.0, 0.0, root_x, root_y),
                bubble=False,
            )
        if target is not None:
            target._set_hovered(True)
            self._deliver(
                target,
                PointerEvent(EventType.POINTER_ENTER, 0.0, 0.0, root_x, root_y),
                bubble=False,
            )
        return True

    def _deliver(
        self, target: Any, event: Event, *, bubble: bool = True, mask: EventMask = EventMask.NONE
    ) -> bool:
        event._start(self, target)
        current = target
        while _is_widget(current):
            if mask and not current.event_mask & mask:
                current = current.parent
                continue
            event.current_target = current
            if isinstance(event, PointerEvent):
                event.x, event.y = _local_point(current, event.root_x, event.root_y)
            if current.handle_event(event):
                event.handle()
            if not event.default_prevented:
                current.default_action(event)
            if event.handled or event.propagation_stopped or not bubble:
                break
            current = current.parent
        return event.handled


def _is_widget(value: Any) -> bool:
    return bool(getattr(value, '_sui_widget', False))


def _local_point(widget: Any, root_x: float, root_y: float) -> tuple[float, float]:
    x = root_x
    y = root_y
    current = widget
    while _is_widget(current):
        x -= current.bounds.x
        y -= current.bounds.y
        current = current.parent
    return x, y
