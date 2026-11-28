from __future__ import annotations

import heapq
import math
import os
import time
from collections.abc import Callable
from typing import Any

import cairo

from ..sdl3 import ffi, lib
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
from .widgets import RootWidget, Widget


class SdlError(RuntimeError):
    pass


class ScheduledCall:
    def __init__(self, callback: Callable[[], None], interval: float | None) -> None:
        self._callback = callback
        self._interval = interval
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True


class SdlWindow:
    surface: cairo.ImageSurface
    context: cairo.Context[cairo.ImageSurface]

    def __init__(
        self,
        application: SdlApplication,
        title: str,
        root: Widget,
        size: Size | None = None,
        *,
        owner: SdlWindow | None = None,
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
        self.dispatcher = EventDispatcher()
        self._root_parent = RootWidget()
        self._root_parent._adopt(root)
        root.set_theme(self.theme)
        if size is None:
            size = root.size
        self._full_repaint = True
        self.debug_damage = os.getenv('SUI_DEBUG_DAMAGE') == '1'
        self.closed = False
        self.shown = False
        window_width = max(1, round(size[0] * zoom))
        window_height = max(1, round(size[1] * zoom))
        flags = lib.SDL_WINDOW_HIDDEN
        if resizable:
            flags |= lib.SDL_WINDOW_RESIZABLE
        self._window = lib.SDL_CreateWindow(
            title.encode('utf-8'),
            window_width,
            window_height,
            flags,
        )
        if not self._window:
            raise SdlError(_sdl_error())
        self._owned: set[SdlWindow] = set()
        self._owner = owner
        if owner is not None:
            if not lib.SDL_SetWindowParent(self._window, owner._window):
                lib.SDL_DestroyWindow(self._window)
                raise SdlError(_sdl_error())
            owner._owned.add(self)
        self.window_id = int(lib.SDL_GetWindowID(self._window))
        self._renderer = lib.SDL_CreateRenderer(self._window, ffi.NULL)
        if not self._renderer:
            lib.SDL_DestroyWindow(self._window)
            raise SdlError(_sdl_error())
        self._texture: Any = None
        self._pixels = bytearray()
        self._pixel_array: Any = None
        self._width, self._height = self._pixel_size()
        self._device_ratio = self._width / window_width
        self.scale = zoom * self._device_ratio
        self._create_rendering_resources(self._width, self._height)
        self.layout()

    @property
    def size(self) -> tuple[int, int]:
        """Window size in physical pixels."""
        return self._width, self._height

    @property
    def position(self) -> Position:
        """Window position on the desktop in physical pixels."""
        x, y = ffi.new('int *'), ffi.new('int *')
        if not lib.SDL_GetWindowPosition(self._window, x, y):
            raise SdlError(_sdl_error())
        return x[0], y[0]

    def move(self, position: Position) -> None:
        """Move the window to a desktop position in physical pixels."""
        if not lib.SDL_SetWindowPosition(self._window, *position):
            raise SdlError(_sdl_error())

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
        top, left, bottom, right = (ffi.new('int *') for _ in range(4))
        if not lib.SDL_GetWindowBordersSize(self._window, top, left, bottom, right):
            return 0, 0, 0, 0
        return top[0], left[0], bottom[0], right[0]

    def resize(self, size: Size) -> None:
        """Resize the window to a size in physical pixels."""
        width, height = size
        requested = (round(width / self._device_ratio), round(height / self._device_ratio))
        if not lib.SDL_SetWindowSize(self._window, *requested):
            raise SdlError(_sdl_error())
        self._resize(*self._pixel_size())

    def set_geometry(self, position: Position, size: Size) -> None:
        self.move(position)
        self.resize(size)

    def layout(self) -> None:
        self._root_parent.layout_dirty = False
        window_bounds = Rect(0.0, 0.0, self._width / self.scale, self._height / self.scale)
        self.root.layout(align(window_bounds, self.root.size, (Align.STRETCH, Align.STRETCH)))
        self._full_repaint = True

    def _ensure_layout(self) -> None:
        if self._root_parent.layout_dirty:
            self.layout()

    @property
    def _needs_paint(self) -> bool:
        return (
            self._full_repaint
            or self._root_parent.layout_dirty
            or bool(self._root_parent.pending_damage)
        )

    def render(self) -> bool:
        """Paint pending damage and return whether a frame was presented."""
        if self.closed or not self._needs_paint:
            return False
        root = self.root
        self._ensure_layout()
        pending = self._root_parent.pending_damage
        self._root_parent.pending_damage = []
        regions = self._damage_regions(pending)
        if not regions:
            return False

        context = self.context
        outlines: list[tuple[int, int, int, int]] = []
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
            context.set_source_rgba(*self.style.bg)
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
        self.surface.flush()
        if not lib.SDL_UpdateTexture(
            self._texture,
            ffi.NULL,
            self._pixel_array,
            self.surface.get_stride(),
        ):
            raise SdlError(_sdl_error())
        if not lib.SDL_RenderTexture(self._renderer, self._texture, ffi.NULL, ffi.NULL):
            raise SdlError(_sdl_error())
        if outlines:
            if not lib.SDL_SetRenderDrawColor(self._renderer, 255, 0, 255, 255):
                raise SdlError(_sdl_error())
            for bounds in outlines:
                rect = ffi.new('SDL_FRect *', bounds)
                if not lib.SDL_RenderRect(self._renderer, rect):
                    raise SdlError(_sdl_error())
        if not lib.SDL_RenderPresent(self._renderer):
            raise SdlError(_sdl_error())
        return True

    def _damage_regions(self, pending: list[Rect]) -> list[Rect]:
        bounds = Rect(0, 0, self._width / self.scale, self._height / self.scale)
        if self._full_repaint:
            self._full_repaint = False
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
        lib.SDL_ShowWindow(self._window)
        self.shown = True

    def handle_event(self, event: Any) -> bool:
        return False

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
        if self._texture:
            lib.SDL_DestroyTexture(self._texture)
            self._texture = None
        if self._renderer:
            lib.SDL_DestroyRenderer(self._renderer)
            self._renderer = None
        if self._window:
            lib.SDL_DestroyWindow(self._window)
            self._window = None

    def _pixel_size(self) -> tuple[int, int]:
        width, height = ffi.new('int *'), ffi.new('int *')
        if not lib.SDL_GetWindowSizeInPixels(self._window, width, height):
            raise SdlError(_sdl_error())
        return width[0], height[0]

    def _resize(self, width: int, height: int) -> None:
        width = max(1, width)
        height = max(1, height)
        if (width, height) == (self._width, self._height):
            return
        self._width = width
        self._height = height
        self._create_rendering_resources(width, height)
        self.layout()

    def _create_rendering_resources(self, width: int, height: int) -> None:
        if self._texture:
            lib.SDL_DestroyTexture(self._texture)
        stride = cairo.ImageSurface.format_stride_for_width(cairo.FORMAT_ARGB32, width)
        self._pixels = bytearray(stride * height)
        self._pixel_array = ffi.from_buffer(self._pixels)
        self.surface = cairo.ImageSurface.create_for_data(
            self._pixels,
            cairo.FORMAT_ARGB32,
            width,
            height,
            stride,
        )
        self.context = cairo.Context(self.surface)
        self._texture = lib.SDL_CreateTexture(
            self._renderer,
            lib.SDL_PIXELFORMAT_ARGB8888,
            lib.SDL_TEXTUREACCESS_STREAMING,
            width,
            height,
        )
        if not self._texture:
            raise SdlError(_sdl_error())
        lib.SDL_SetTextureBlendMode(self._texture, lib.SDL_BLENDMODE_NONE)


class SdlApplication:
    def __init__(self) -> None:
        if not lib.SDL_Init(lib.SDL_INIT_VIDEO):
            raise SdlError(_sdl_error())
        self._windows: dict[int, SdlWindow] = {}
        self._scheduled: list[tuple[float, int, ScheduledCall]] = []
        self._schedule_sequence = 0
        self._closed = False

    def create_window(
        self,
        title: str,
        root: Widget,
        size: Size | None = None,
        *,
        owner: SdlWindow | None = None,
        scale: float | None = None,
        theme: Theme | None = None,
        resizable: bool = True,
        show: bool = True,
    ) -> SdlWindow:
        """Create a window, optionally using the root's preferred logical size."""
        window = SdlWindow(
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

    def poll_events(self) -> set[SdlWindow]:
        """Dispatch queued events and return windows with pending paint or layout."""
        event = ffi.new('SDL_Event *')
        while lib.SDL_PollEvent(event):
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
                received = lib.SDL_WaitEventTimeout(event, timeout if timeout is not None else 100)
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
        lib.SDL_QuitSubSystem(lib.SDL_INIT_VIDEO)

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
        if event.type == lib.SDL_EVENT_QUIT:
            for close_window in list(self._windows.values()):
                close_window.close()
            return False
        window_id = _event_window_id(event)
        window = self._windows.get(window_id)
        if window is not None and not window.closed:
            self._dispatch(window, event)
        return True

    def _dispatch(self, window: SdlWindow, event: Any) -> None:
        dispatcher = window.dispatcher
        root = window.root
        if lib.SDL_EVENT_WINDOW_FIRST <= event.type <= lib.SDL_EVENT_WINDOW_LAST:
            if event.type == lib.SDL_EVENT_WINDOW_CLOSE_REQUESTED:
                close_event = WindowEvent(EventType.WINDOW_CLOSE)
                dispatcher.dispatch(root, close_event)
                if not close_event.default_prevented:
                    window.close()
                return
            if event.type in (
                lib.SDL_EVENT_WINDOW_RESIZED,
                lib.SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED,
            ):
                width, height = window._pixel_size()
                window._resize(width, height)
                dispatcher.dispatch(root, WindowEvent(EventType.WINDOW_RESIZE, width, height))
            elif event.type == lib.SDL_EVENT_WINDOW_EXPOSED:
                window._full_repaint = True
            elif event.type == lib.SDL_EVENT_WINDOW_MOUSE_LEAVE:
                dispatcher.pointer_leave()
            elif event.type == lib.SDL_EVENT_WINDOW_FOCUS_GAINED:
                dispatcher.dispatch(root, WindowEvent(EventType.FOCUS_GAINED))
            elif event.type == lib.SDL_EVENT_WINDOW_FOCUS_LOST:
                dispatcher.dispatch(root, WindowEvent(EventType.FOCUS_LOST))
            return

        window._ensure_layout()
        scale = window.scale
        if event.type == lib.SDL_EVENT_MOUSE_MOTION:
            x = event.motion.x / scale
            y = event.motion.y / scale
            dispatcher.dispatch(root, PointerEvent(EventType.POINTER_MOVE, x, y, x, y))
        elif event.type in (lib.SDL_EVENT_MOUSE_BUTTON_DOWN, lib.SDL_EVENT_MOUSE_BUTTON_UP):
            x = event.button.x / scale
            y = event.button.y / scale
            event_type = (
                EventType.POINTER_DOWN
                if event.type == lib.SDL_EVENT_MOUSE_BUTTON_DOWN
                else EventType.POINTER_UP
            )
            dispatcher.dispatch(
                root, PointerEvent(event_type, x, y, x, y, int(event.button.button))
            )
        elif event.type == lib.SDL_EVENT_MOUSE_WHEEL:
            x = dispatcher.pointer_x
            y = dispatcher.pointer_y
            direction = -1 if event.wheel.direction == lib.SDL_MOUSEWHEEL_FLIPPED else 1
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
        elif event.type in (lib.SDL_EVENT_KEY_DOWN, lib.SDL_EVENT_KEY_UP):
            event_type = (
                EventType.KEY_DOWN if event.type == lib.SDL_EVENT_KEY_DOWN else EventType.KEY_UP
            )
            dispatcher.dispatch(
                root,
                KeyEvent(
                    event_type,
                    int(event.key.key),
                    int(event.key.mod),
                    bool(event.key.repeat),
                ),
            )
        elif event.type == lib.SDL_EVENT_TEXT_INPUT:
            text = ffi.string(event.text.text).decode('utf-8')
            dispatcher.dispatch(root, TextInputEvent(EventType.TEXT_INPUT, text))


def _event_window_id(event: Any) -> int:
    if lib.SDL_EVENT_WINDOW_FIRST <= event.type <= lib.SDL_EVENT_WINDOW_LAST:
        return int(event.window.windowID)
    if event.type == lib.SDL_EVENT_MOUSE_MOTION:
        return int(event.motion.windowID)
    if event.type in (lib.SDL_EVENT_MOUSE_BUTTON_DOWN, lib.SDL_EVENT_MOUSE_BUTTON_UP):
        return int(event.button.windowID)
    if event.type == lib.SDL_EVENT_MOUSE_WHEEL:
        return int(event.wheel.windowID)
    if event.type in (lib.SDL_EVENT_KEY_DOWN, lib.SDL_EVENT_KEY_UP):
        return int(event.key.windowID)
    if event.type == lib.SDL_EVENT_TEXT_INPUT:
        return int(event.text.windowID)
    return 0


def _sdl_error() -> str:
    error = lib.SDL_GetError()
    return ffi.string(error).decode('utf-8', errors='replace') if error else 'unknown SDL3 error'


__all__ = ['ScheduledCall', 'SdlApplication', 'SdlError', 'SdlWindow']
