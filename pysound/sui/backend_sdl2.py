from __future__ import annotations

import ctypes
import math
import os
from collections.abc import Callable
from typing import Any

import cairo
import sdl2  # type: ignore[import-untyped]

from .events import (
    EventDispatcher,
    EventType,
    KeyEvent,
    PointerEvent,
    TextInputEvent,
    WindowEvent,
)
from .styles import LIGHT_THEME, Color, Theme, WindowStyle, merge_style
from .types import Rect, Size
from .widgets import RootWidget, Widget


class SdlError(RuntimeError):
    pass


class SdlWindow:
    surface: cairo.ImageSurface
    context: cairo.Context[cairo.ImageSurface]

    def __init__(
        self,
        application: SdlApplication,
        title: str,
        size: Size,
        *,
        scale: float | None = None,
        theme: Theme = LIGHT_THEME,
        resizable: bool = True,
    ) -> None:
        if scale is None:
            try:
                scale = float(os.getenv('SUI_ZOOM', '1.0'))
            except ValueError as exc:
                raise ValueError('SUI_ZOOM must be a positive finite number') from exc
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError('SUI_ZOOM must be a positive finite number')
        elif not math.isfinite(scale) or scale <= 0:
            raise ValueError('scale must be a positive finite number')
        self.application = application
        self.scale = float(scale)
        self.theme = theme
        self.style: WindowStyle[Color] = merge_style(theme.window, {}, theme)
        self.root: Widget | None = None
        self.dispatcher: EventDispatcher | None = None
        self._root_parent = RootWidget()
        self._full_repaint = True
        self.debug_damage = os.getenv('SUI_DEBUG_DAMAGE') == '1'
        self.closed = False
        self.shown = False
        self._width = max(1, round(size[0] * self.scale))
        self._height = max(1, round(size[1] * self.scale))
        flags = sdl2.SDL_WINDOW_HIDDEN
        if resizable:
            flags |= sdl2.SDL_WINDOW_RESIZABLE
        self._window = sdl2.SDL_CreateWindow(
            title.encode('utf-8'),
            sdl2.SDL_WINDOWPOS_CENTERED,
            sdl2.SDL_WINDOWPOS_CENTERED,
            self._width,
            self._height,
            flags,
        )
        if not self._window:
            raise SdlError(_sdl_error())
        self.window_id = int(sdl2.SDL_GetWindowID(self._window))
        self._renderer = sdl2.SDL_CreateRenderer(
            self._window,
            -1,
            sdl2.SDL_RENDERER_ACCELERATED | sdl2.SDL_RENDERER_PRESENTVSYNC,
        )
        if not self._renderer:
            self._renderer = sdl2.SDL_CreateRenderer(self._window, -1, sdl2.SDL_RENDERER_SOFTWARE)
        if not self._renderer:
            sdl2.SDL_DestroyWindow(self._window)
            raise SdlError(_sdl_error())
        self._texture: Any = None
        self._pixels = bytearray()
        self._pixel_array: Any = None
        self._create_rendering_resources(self._width, self._height)

    @property
    def size(self) -> Size:
        return round(self._width / self.scale), round(self._height / self.scale)

    def set_root(self, root: Widget) -> Widget:
        if self.root is not None:
            raise RuntimeError('window already has a root widget')
        self._root_parent._adopt(root)
        self._root_parent._apply_theme(self.theme)
        root._apply_theme(self.theme)
        self.root = root
        self.dispatcher = EventDispatcher(root)
        self.layout()
        return root

    def layout(self) -> None:
        if self.root is not None:
            self._root_parent.layout_dirty = False
            width, height = self.size
            self.root.layout(Rect(0.0, 0.0, width, height))
            self._full_repaint = True

    def _ensure_layout(self) -> None:
        if self._root_parent.layout_dirty:
            self.layout()

    @property
    def _needs_paint(self) -> bool:
        return self.root is not None and (
            self._full_repaint
            or self._root_parent.layout_dirty
            or bool(self._root_parent.pending_damage)
        )

    def render(self) -> bool:
        """Paint pending damage and return whether a frame was presented."""
        root = self.root
        if self.closed or root is None or not self._needs_paint:
            return False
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
        if (
            sdl2.SDL_UpdateTexture(
                self._texture,
                None,
                self._pixel_array,
                self.surface.get_stride(),
            )
            != 0
        ):
            raise SdlError(_sdl_error())
        if sdl2.SDL_RenderCopy(self._renderer, self._texture, None, None) != 0:
            raise SdlError(_sdl_error())
        if outlines:
            if sdl2.SDL_SetRenderDrawColor(self._renderer, 255, 0, 255, 255) != 0:
                raise SdlError(_sdl_error())
            for bounds in outlines:
                rect = sdl2.SDL_Rect(*bounds)
                if sdl2.SDL_RenderDrawRect(self._renderer, ctypes.byref(rect)) != 0:
                    raise SdlError(_sdl_error())
        sdl2.SDL_RenderPresent(self._renderer)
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
        if not self.closed and not self.shown:
            sdl2.SDL_ShowWindow(self._window)
            self.shown = True
            self._full_repaint = True

    def handle_event(self, event: Any) -> bool:
        return False

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.application._windows.pop(self.window_id, None)
        if self._texture:
            sdl2.SDL_DestroyTexture(self._texture)
            self._texture = None
        if self._renderer:
            sdl2.SDL_DestroyRenderer(self._renderer)
            self._renderer = None
        if self._window:
            sdl2.SDL_DestroyWindow(self._window)
            self._window = None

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
            sdl2.SDL_DestroyTexture(self._texture)
        stride = cairo.ImageSurface.format_stride_for_width(cairo.FORMAT_ARGB32, width)
        self._pixels = bytearray(stride * height)
        array_type = ctypes.c_ubyte * len(self._pixels)
        self._pixel_array = array_type.from_buffer(self._pixels)
        self.surface = cairo.ImageSurface.create_for_data(
            self._pixels,
            cairo.FORMAT_ARGB32,
            width,
            height,
            stride,
        )
        self.context = cairo.Context(self.surface)
        self._texture = sdl2.SDL_CreateTexture(
            self._renderer,
            sdl2.SDL_PIXELFORMAT_ARGB8888,
            sdl2.SDL_TEXTUREACCESS_STREAMING,
            width,
            height,
        )
        if not self._texture:
            raise SdlError(_sdl_error())
        sdl2.SDL_SetTextureBlendMode(self._texture, sdl2.SDL_BLENDMODE_NONE)


class SdlApplication:
    def __init__(self) -> None:
        if sdl2.SDL_Init(sdl2.SDL_INIT_VIDEO) != 0:
            raise SdlError(_sdl_error())
        self._windows: dict[int, SdlWindow] = {}
        self._closed = False

    def create_window(
        self,
        title: str,
        size: Size,
        *,
        scale: float | None = None,
        theme: Theme = LIGHT_THEME,
        resizable: bool = True,
    ) -> SdlWindow:
        window = SdlWindow(
            self,
            title,
            size,
            scale=scale,
            theme=theme,
            resizable=resizable,
        )
        self._windows[window.window_id] = window
        return window

    def poll_events(self) -> set[SdlWindow]:
        """Dispatch queued events and return windows with pending paint or layout."""
        event = sdl2.SDL_Event()
        while sdl2.SDL_PollEvent(ctypes.byref(event)):
            if event.type == sdl2.SDL_QUIT:
                for close_window in list(self._windows.values()):
                    close_window.close()
                break
            window_id = _event_window_id(event)
            window = self._windows.get(window_id)
            if window is None or window.closed:
                continue
            self._dispatch(window, event)
        return {window for window in self._windows.values() if window._needs_paint}

    def run(self, idle: Callable[[], None] | None = None) -> None:
        startup_windows = list(self._windows.values())
        for window in startup_windows:
            window.render()
        for window in startup_windows:
            window.show()
            window.render()
        try:
            while self._windows:
                self.poll_events()
                if idle is not None:
                    idle()
                presented = False
                for window in list(self._windows.values()):
                    if window.render():
                        presented = True
                if not presented:
                    sdl2.SDL_Delay(5)
        finally:
            self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for window in list(self._windows.values()):
            window.close()
        sdl2.SDL_QuitSubSystem(sdl2.SDL_INIT_VIDEO)

    def _dispatch(self, window: SdlWindow, event: Any) -> None:
        dispatcher = window.dispatcher
        if event.type == sdl2.SDL_WINDOWEVENT:
            window_event = event.window.event
            if window_event == sdl2.SDL_WINDOWEVENT_CLOSE:
                window.close()
                return
            if window_event in (sdl2.SDL_WINDOWEVENT_SIZE_CHANGED, sdl2.SDL_WINDOWEVENT_RESIZED):
                window._resize(event.window.data1, event.window.data2)
                if dispatcher is not None:
                    width, height = window.size
                    dispatcher.dispatch(WindowEvent(EventType.WINDOW_RESIZE, width, height))
            elif window_event == sdl2.SDL_WINDOWEVENT_EXPOSED:
                window._full_repaint = True
            elif dispatcher is not None:
                if window_event == sdl2.SDL_WINDOWEVENT_LEAVE:
                    dispatcher.pointer_leave()
                elif window_event == sdl2.SDL_WINDOWEVENT_FOCUS_GAINED:
                    dispatcher.dispatch(WindowEvent(EventType.FOCUS_GAINED))
                elif window_event == sdl2.SDL_WINDOWEVENT_FOCUS_LOST:
                    dispatcher.dispatch(WindowEvent(EventType.FOCUS_LOST))
            return

        if dispatcher is None:
            return
        window._ensure_layout()
        scale = window.scale
        if event.type == sdl2.SDL_MOUSEMOTION:
            x = event.motion.x / scale
            y = event.motion.y / scale
            dispatcher.dispatch(PointerEvent(EventType.POINTER_MOVE, x, y, x, y))
        elif event.type in (sdl2.SDL_MOUSEBUTTONDOWN, sdl2.SDL_MOUSEBUTTONUP):
            x = event.button.x / scale
            y = event.button.y / scale
            event_type = (
                EventType.POINTER_DOWN
                if event.type == sdl2.SDL_MOUSEBUTTONDOWN
                else EventType.POINTER_UP
            )
            dispatcher.dispatch(PointerEvent(event_type, x, y, x, y, int(event.button.button)))
        elif event.type == sdl2.SDL_MOUSEWHEEL:
            x = dispatcher.pointer_x
            y = dispatcher.pointer_y
            direction = -1 if event.wheel.direction == sdl2.SDL_MOUSEWHEEL_FLIPPED else 1
            dispatcher.dispatch(
                PointerEvent(
                    EventType.WHEEL,
                    x,
                    y,
                    x,
                    y,
                    wheel_x=float(event.wheel.x * direction),
                    wheel_y=float(event.wheel.y * direction),
                )
            )
        elif event.type in (sdl2.SDL_KEYDOWN, sdl2.SDL_KEYUP):
            event_type = EventType.KEY_DOWN if event.type == sdl2.SDL_KEYDOWN else EventType.KEY_UP
            dispatcher.dispatch(
                KeyEvent(
                    event_type,
                    int(event.key.keysym.sym),
                    int(event.key.keysym.mod),
                    bool(event.key.repeat),
                )
            )
        elif event.type == sdl2.SDL_TEXTINPUT:
            raw = bytes(event.text.text).split(b'\0', 1)[0]
            dispatcher.dispatch(TextInputEvent(EventType.TEXT_INPUT, raw.decode('utf-8')))


def _event_window_id(event: Any) -> int:
    if event.type == sdl2.SDL_WINDOWEVENT:
        return int(event.window.windowID)
    if event.type == sdl2.SDL_MOUSEMOTION:
        return int(event.motion.windowID)
    if event.type in (sdl2.SDL_MOUSEBUTTONDOWN, sdl2.SDL_MOUSEBUTTONUP):
        return int(event.button.windowID)
    if event.type == sdl2.SDL_MOUSEWHEEL:
        return int(event.wheel.windowID)
    if event.type in (sdl2.SDL_KEYDOWN, sdl2.SDL_KEYUP):
        return int(event.key.windowID)
    if event.type == sdl2.SDL_TEXTINPUT:
        return int(event.text.windowID)
    return 0


def _sdl_error() -> str:
    error = sdl2.SDL_GetError()
    return error.decode('utf-8', errors='replace') if error else 'unknown SDL2 error'


__all__ = ['SdlApplication', 'SdlError', 'SdlWindow']
