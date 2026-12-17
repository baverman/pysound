from __future__ import annotations

import heapq
import math
import os
import time
from collections.abc import Callable
from typing import Any

import cairo

from .. import sdl3
from ..sdl3 import ffi
from .events import (
    EventDispatcher,
    EventType,
    KeyEvent,
    PointerEvent,
    TextInputEvent,
    WindowEvent,
)
from .layout import Align, align
from .styles import LIGHT, WindowStyle
from .theme import Theme
from .types import Position, Rect, Size
from .widgets import FloatingLayer, RootWidget, Widget


class ScheduledCall:
    def __init__(self, callback: Callable[[], None], interval: float | None) -> None:
        self._callback = callback
        self._interval = interval
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True


class _Buffer:
    def __init__(self, width: int, height: int, blend_mode: int) -> None:
        self.surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
        self.context = cairo.Context(self.surface)
        # Keep Cairo's pixel memory pinned while SDL borrows it.
        self._pixels = ffi.from_buffer(self.surface.get_data())
        self.source = sdl3.SDL_CreateSurfaceFrom(
            width, height, sdl3.SDL_PIXELFORMAT_ARGB8888, self._pixels, self.surface.get_stride()
        )
        try:
            sdl3.SDL_SetSurfaceBlendMode(self.source, blend_mode)
        except RuntimeError:
            self.close()
            raise

    def close(self) -> None:
        sdl3.SDL_DestroySurface(self.source)


class Window:
    surface: cairo.ImageSurface
    context: cairo.Context[cairo.ImageSurface]

    def __init__(
        self,
        application: Application,
        title: str,
        root: Widget,
        size: Size | None = None,
        *,
        owner: Window | None = None,
        scale: float | None = None,
        theme: Theme | None = None,
        resizable: bool = True,
    ) -> None:
        if scale is None:
            try:
                zoom = float(os.getenv('SUI_ZOOM', '1.0'))
            except ValueError as exc:
                raise ValueError('SUI_ZOOM must be a positive finite number') from exc
            if not math.isfinite(zoom) or zoom <= 0:
                raise ValueError('SUI_ZOOM must be a positive finite number')
        else:
            zoom = float(scale)
            if not math.isfinite(zoom) or zoom <= 0:
                raise ValueError('scale must be a positive finite number')
        self.application = application
        self.theme = Theme(LIGHT) if theme is None else theme
        self.style = self.theme.resolve('window', WindowStyle)
        self.root = root
        self.dispatcher = EventDispatcher(
            clipboard_get=sdl3.SDL_GetClipboardText,
            clipboard_set=sdl3.SDL_SetClipboardText,
        )
        self._key_listeners: list[Callable[[KeyEvent], None]] = []
        self._root_parent = RootWidget()
        self._floating = FloatingLayer()
        self._root_parent.floating = self._floating
        self._root_parent._adopt(root)
        root.set_theme(self.theme)
        if size is None:
            size = root.size
        self._full_repaint = True
        self._size_changed = True
        self.debug_damage = os.getenv('SUI_DEBUG_DAMAGE') == '1'
        self.closed = False
        self.shown = False
        window_width = max(1, round(size[0] * zoom))
        window_height = max(1, round(size[1] * zoom))
        flags = sdl3.SDL_WINDOW_HIDDEN
        if resizable:
            flags |= sdl3.SDL_WINDOW_RESIZABLE
        self._window = sdl3.SDL_CreateWindow(title, window_width, window_height, flags)
        self.dispatcher.focus_changed = self._focus_changed
        self._owned: set[Window] = set()
        self._owner = owner
        if owner is not None:
            try:
                sdl3.SDL_SetWindowParent(self._window, owner._window)
            except RuntimeError:
                sdl3.SDL_DestroyWindow(self._window)
                raise
            owner._owned.add(self)
        self.window_id = sdl3.SDL_GetWindowID(self._window)
        self._main: _Buffer | None = None
        self._overlay: _Buffer | None = None
        self._width, self._height = self._pixel_size()
        self._device_ratio = self._width / window_width
        self.scale = zoom * self._device_ratio
        try:
            self._create_rendering_resources(self._width, self._height)
            self.layout()
        except Exception:
            self.close()
            raise

    @property
    def size(self) -> tuple[int, int]:
        """Window size in physical pixels."""
        return self._width, self._height

    @property
    def position(self) -> Position:
        """Window position on the desktop in physical pixels."""
        return sdl3.SDL_GetWindowPosition(self._window)

    def move(self, position: Position) -> None:
        """Move the window to a desktop position in physical pixels."""
        sdl3.SDL_SetWindowPosition(self._window, *position)

    @property
    def frame(self) -> Rect:
        """Window frame on the desktop, including decorations."""
        top, left, bottom, right = self._borders()
        x, y = self.position
        return Rect(x - left, y - top, self._width + left + right, self._height + top + bottom)

    def move_frame(self, position: Position) -> None:
        """Move the window frame, including decorations, to a desktop position."""
        top, left, _, _ = self._borders()
        self.move((position[0] + left, position[1] + top))

    def _borders(self) -> tuple[int, int, int, int]:
        try:
            return sdl3.SDL_GetWindowBordersSize(self._window)
        except RuntimeError:
            return 0, 0, 0, 0

    def resize(self, size: Size) -> None:
        """Resize the window to a size in physical pixels."""
        width, height = size
        requested = (round(width / self._device_ratio), round(height / self._device_ratio))
        sdl3.SDL_SetWindowSize(self._window, *requested)
        self._size_changed = True

    def set_geometry(self, position: Position, size: Size) -> None:
        self.move(position)
        self.resize(size)

    def layout(self) -> None:
        self._root_parent.layout_dirty = False
        window_bounds = Rect(0.0, 0.0, self._width / self.scale, self._height / self.scale)
        self._root_parent.bounds = window_bounds
        self._floating.invalidate_layout()
        self.root.layout(align(window_bounds, self.root.size, (Align.STRETCH, Align.STRETCH)))
        self._full_repaint = True

    def _ensure_layout(self) -> None:
        if self._size_changed:
            self._size_changed = False
            width, height = self._pixel_size()
            if (width, height) != (self._width, self._height):
                self._create_rendering_resources(width, height)
                self._width, self._height = width, height
                self._root_parent.layout_dirty = True
        if self._root_parent.layout_dirty:
            self.layout()

    @property
    def _needs_paint(self) -> bool:
        return (
            self._size_changed
            or self._full_repaint
            or self._root_parent.layout_dirty
            or bool(self._root_parent.pending_damage)
            or self._floating.layout_dirty
            or bool(self._floating.pending_damage)
        )

    def render(self) -> bool:
        """Paint pending damage and return whether a frame was presented."""
        if self.closed or not self._needs_paint:
            return False
        self._ensure_layout()
        layer = self._floating
        if layer.layout_dirty:
            layer.layout(self._root_parent.bounds)
        regions = self._damage_regions(self._root_parent, self._full_repaint)
        self._full_repaint = False
        floating_regions = self._damage_regions(layer)
        if not regions and not floating_regions:
            return False

        assert self._main is not None
        outlines: list[tuple[int, int, int, int]] = []
        if regions:
            self._paint(self._main, self.root, regions, self.style.bg, outlines)
        if layer.items:
            if self._overlay is None:
                self._overlay = _Buffer(*self.size, sdl3.SDL_BLENDMODE_BLEND_PREMULTIPLIED)
            if floating_regions:
                self._paint(self._overlay, layer, floating_regions, (0, 0, 0, 0), outlines)
        elif self._overlay is not None:
            self._overlay.close()
            self._overlay = None

        # SDL invalidates the window surface on resize.
        target = sdl3.SDL_GetWindowSurface(self._window)
        sdl3.SDL_BlitSurface(self._main.source, ffi.NULL, target, ffi.NULL)
        if self._overlay is not None:
            sdl3.SDL_BlitSurface(self._overlay.source, ffi.NULL, target, ffi.NULL)
        if outlines:
            self._draw_outlines(target, outlines)
        sdl3.SDL_UpdateWindowSurface(self._window)
        return True

    def _paint(
        self,
        buffer: _Buffer,
        root: Widget,
        regions: list[Rect],
        background: tuple[float, float, float, float],
        outlines: list[tuple[int, int, int, int]],
    ) -> None:
        context = buffer.context
        for region in regions:
            # Clip in device pixels so the background clear does not leave partial pixels.
            left = math.floor(region.x * self.scale)
            top = math.floor(region.y * self.scale)
            right = min(self._width, math.ceil((region.x + region.width) * self.scale))
            bottom = min(self._height, math.ceil((region.y + region.height) * self.scale))
            if self.debug_damage:
                outlines.append((left, top, right - left, bottom - top))
            context.save()
            context.identity_matrix()
            context.new_path()
            context.rectangle(left, top, right - left, bottom - top)
            context.clip()
            context.save()
            context.set_operator(cairo.OPERATOR_SOURCE)
            context.set_source_rgba(*background)
            context.paint()
            context.restore()
            context.scale(self.scale, self.scale)
            damage = Rect(
                left / self.scale,
                top / self.scale,
                (right - left) / self.scale,
                (bottom - top) / self.scale,
            )
            if root.visible:
                root.draw(context, damage)
            context.restore()
        buffer.surface.flush()

    @staticmethod
    def _draw_outlines(target: sdl3.SDL_Surface, outlines: list[tuple[int, int, int, int]]) -> None:
        color = sdl3.SDL_MapSurfaceRGB(target, 255, 0, 255)
        edges = []
        for x, y, w, h in outlines:
            edges.append((x, y, w, 1))
            edges.append((x, y + h - 1, w, 1))
            edges.append((x, y, 1, h))
            edges.append((x + w - 1, y, 1, h))
        sdl3.SDL_FillSurfaceRects(target, edges, color)

    def _damage_regions(self, layer: RootWidget, full: bool = False) -> list[Rect]:
        pending, layer.pending_damage = layer.pending_damage, []
        bounds = self._root_parent.bounds
        if full:
            return [bounds]
        regions = [
            clipped for rect in pending if (clipped := bounds.intersection(rect)) is not None
        ]
        if len(regions) <= 5:
            return regions
        left = min(rect.x for rect in regions)
        top = min(rect.y for rect in regions)
        right = max(rect.x + rect.width for rect in regions)
        bottom = max(rect.y + rect.height for rect in regions)
        return [Rect(left, top, right - left, bottom - top)]

    def show(self) -> None:
        if self.closed or self.shown:
            return
        self._full_repaint = True
        self.render()
        sdl3.SDL_ShowWindow(self._window)
        self.shown = True

    def add_key_listener(self, listener: Callable[[KeyEvent], None]) -> None:
        self._key_listeners.append(listener)

    def remove_key_listener(self, listener: Callable[[KeyEvent], None]) -> None:
        self._key_listeners.remove(listener)

    def _notify_key(self, event: KeyEvent) -> None:
        for listener in tuple(self._key_listeners):
            listener(event)

    def handle_event(self, event: Any) -> bool:
        return False

    def _focus_changed(self, widget: Widget | None) -> None:
        if widget is not None and getattr(widget, 'accepts_text_input', False):
            sdl3.SDL_StartTextInput(self._window)
        else:
            sdl3.SDL_StopTextInput(self._window)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self._owner is not None:
            self._owner._owned.discard(self)
        for child in list(self._owned):
            child.close()
        self._owned.clear()
        self.application._windows.pop(self.window_id, None)
        self._release_buffers()
        sdl3.SDL_DestroyWindow(self._window)

    def _pixel_size(self) -> tuple[int, int]:
        return sdl3.SDL_GetWindowSizeInPixels(self._window)

    def _release_buffers(self) -> None:
        if self._main is not None:
            self._main.close()
            self._main = None
        if self._overlay is not None:
            self._overlay.close()
            self._overlay = None

    def _create_rendering_resources(self, width: int, height: int) -> None:
        self._release_buffers()
        self._main = _Buffer(width, height, sdl3.SDL_BLENDMODE_NONE)
        self.surface = self._main.surface
        self.context = self._main.context


class Application:
    def __init__(self) -> None:
        sdl3.SDL_SetHint('SDL_VIDEO_X11_ENABLE_XSYNC_EXT', '1')
        sdl3.SDL_SetHint('SDL_FRAMEBUFFER_ACCELERATION', '0')
        sdl3.SDL_Init(sdl3.SDL_INIT_VIDEO)
        self._windows: dict[int, Window] = {}
        self._scheduled: list[tuple[float, int, ScheduledCall]] = []
        self._schedule_sequence = 0
        self._closed = False

    def create_window(
        self,
        title: str,
        root: Widget,
        size: Size | None = None,
        *,
        owner: Window | None = None,
        scale: float | None = None,
        theme: Theme | None = None,
        resizable: bool = True,
        show: bool = True,
    ) -> Window:
        """Create a window, optionally using the root's preferred logical size."""
        window = Window(
            self,
            title,
            root,
            size,
            owner=owner,
            scale=scale,
            theme=theme,
            resizable=resizable,
        )
        self._windows[window.window_id] = window
        if show:
            window.show()
        return window

    def call_later(self, delay: float, callback: Callable[[], None]) -> ScheduledCall:
        return self._schedule(delay, callback, None)

    def call_every(self, interval: float, callback: Callable[[], None]) -> ScheduledCall:
        return self._schedule(interval, callback, interval)

    def poll_events(self) -> set[Window]:
        """Dispatch queued events and return windows with pending paint or layout."""
        event = ffi.new('SDL_Event *')
        while sdl3.SDL_PollEvent(event):
            if not self._process_event(event):
                break
        return {window for window in self._windows.values() if window._needs_paint}

    def run(self) -> None:
        event = ffi.new('SDL_Event *')
        try:
            while self._windows:
                for window in list(self._windows.values()):
                    window.render()
                timeout = self._next_timeout_ms()
                received = sdl3.SDL_WaitEventTimeout(event, timeout if timeout is not None else 100)
                if received and not self._process_event(event):
                    break
                self.poll_events()
                if not self._windows:
                    break
                self._run_due_callbacks()
        finally:
            self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for _, _, call in self._scheduled:
            call.cancel()
        self._scheduled.clear()
        for window in list(self._windows.values()):
            window.close()
        sdl3.SDL_QuitSubSystem(sdl3.SDL_INIT_VIDEO)

    def _schedule(
        self,
        delay: float,
        callback: Callable[[], None],
        interval: float | None,
    ) -> ScheduledCall:
        call = ScheduledCall(callback, interval)
        self._push_scheduled(time.monotonic() + delay, call)
        return call

    def _push_scheduled(self, deadline: float, call: ScheduledCall) -> None:
        sequence = self._schedule_sequence
        self._schedule_sequence += 1
        heapq.heappush(self._scheduled, (deadline, sequence, call))

    def _next_timeout_ms(self) -> int | None:
        while self._scheduled and self._scheduled[0][2].cancelled:
            heapq.heappop(self._scheduled)
        if not self._scheduled:
            return None
        remaining = self._scheduled[0][0] - time.monotonic()
        return max(0, math.ceil(remaining * 1000))

    def _run_due_callbacks(self) -> None:
        now = time.monotonic()
        due: list[ScheduledCall] = []
        while self._scheduled and self._scheduled[0][0] <= now:
            _, _, call = heapq.heappop(self._scheduled)
            if not call.cancelled:
                due.append(call)
        for call in due:
            if call.cancelled or self._closed:
                continue
            call._callback()
            if call._interval is not None and not call.cancelled and not self._closed:
                self._push_scheduled(time.monotonic() + call._interval, call)

    def _process_event(self, event: Any) -> bool:
        if event.type == sdl3.SDL_EVENT_QUIT:
            for close_window in list(self._windows.values()):
                close_window.close()
            return False
        window_id = _event_window_id(event)
        window = self._windows.get(window_id)
        if window is not None and not window.closed:
            self._dispatch(window, event)
        return True

    def _dispatch(self, window: Window, event: Any) -> None:
        dispatcher = window.dispatcher
        root = window.root
        if sdl3.SDL_EVENT_WINDOW_FIRST <= event.type <= sdl3.SDL_EVENT_WINDOW_LAST:
            if event.type == sdl3.SDL_EVENT_WINDOW_CLOSE_REQUESTED:
                close_event = WindowEvent(EventType.WINDOW_CLOSE)
                dispatcher.dispatch(root, close_event)
                if not close_event.default_prevented:
                    window.close()
                return
            if event.type in (
                sdl3.SDL_EVENT_WINDOW_RESIZED,
                sdl3.SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED,
            ):
                window._size_changed = True
                width, height = window._pixel_size()
                dispatcher.dispatch(root, WindowEvent(EventType.WINDOW_RESIZE, width, height))
            elif event.type == sdl3.SDL_EVENT_WINDOW_EXPOSED:
                window._size_changed = True
                window._full_repaint = True
            elif event.type == sdl3.SDL_EVENT_WINDOW_MOUSE_LEAVE:
                dispatcher.pointer_leave()
            elif event.type == sdl3.SDL_EVENT_WINDOW_FOCUS_GAINED:
                dispatcher.dispatch(root, WindowEvent(EventType.FOCUS_GAINED))
            elif event.type == sdl3.SDL_EVENT_WINDOW_FOCUS_LOST:
                dispatcher.dispatch(root, WindowEvent(EventType.FOCUS_LOST))
            return

        window._ensure_layout()
        scale = window.scale
        if event.type == sdl3.SDL_EVENT_MOUSE_MOTION:
            x = event.motion.x / scale
            y = event.motion.y / scale
            dispatcher.dispatch(root, PointerEvent(EventType.POINTER_MOVE, x, y, x, y))
        elif event.type in (sdl3.SDL_EVENT_MOUSE_BUTTON_DOWN, sdl3.SDL_EVENT_MOUSE_BUTTON_UP):
            x = event.button.x / scale
            y = event.button.y / scale
            event_type = (
                EventType.POINTER_DOWN
                if event.type == sdl3.SDL_EVENT_MOUSE_BUTTON_DOWN
                else EventType.POINTER_UP
            )
            dispatcher.dispatch(
                root, PointerEvent(event_type, x, y, x, y, int(event.button.button))
            )
        elif event.type == sdl3.SDL_EVENT_MOUSE_WHEEL:
            x = dispatcher.pointer_x
            y = dispatcher.pointer_y
            direction = -1 if event.wheel.direction == sdl3.SDL_MOUSEWHEEL_FLIPPED else 1
            dispatcher.dispatch(
                root,
                PointerEvent(
                    EventType.WHEEL,
                    x,
                    y,
                    x,
                    y,
                    wheel_x=float(event.wheel.x * direction),
                    wheel_y=float(event.wheel.y * direction),
                ),
            )
        elif event.type in (sdl3.SDL_EVENT_KEY_DOWN, sdl3.SDL_EVENT_KEY_UP):
            event_type = (
                EventType.KEY_DOWN if event.type == sdl3.SDL_EVENT_KEY_DOWN else EventType.KEY_UP
            )
            key_event = KeyEvent(
                event_type,
                int(event.key.key),
                int(event.key.mod),
                bool(event.key.repeat),
                int(event.key.scancode),
            )
            window._notify_key(key_event)
            dispatcher.dispatch(root, key_event)
        elif event.type == sdl3.SDL_EVENT_TEXT_INPUT:
            text = ffi.string(event.text.text).decode('utf-8')
            dispatcher.dispatch(root, TextInputEvent(EventType.TEXT_INPUT, text))


def _event_window_id(event: Any) -> int:
    if sdl3.SDL_EVENT_WINDOW_FIRST <= event.type <= sdl3.SDL_EVENT_WINDOW_LAST:
        return int(event.window.windowID)
    if event.type == sdl3.SDL_EVENT_MOUSE_MOTION:
        return int(event.motion.windowID)
    if event.type in (sdl3.SDL_EVENT_MOUSE_BUTTON_DOWN, sdl3.SDL_EVENT_MOUSE_BUTTON_UP):
        return int(event.button.windowID)
    if event.type == sdl3.SDL_EVENT_MOUSE_WHEEL:
        return int(event.wheel.windowID)
    if event.type in (sdl3.SDL_EVENT_KEY_DOWN, sdl3.SDL_EVENT_KEY_UP):
        return int(event.key.windowID)
    if event.type == sdl3.SDL_EVENT_TEXT_INPUT:
        return int(event.text.windowID)
    return 0


__all__ = ['Application', 'ScheduledCall', 'Window']
