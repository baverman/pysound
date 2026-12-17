from __future__ import annotations

from typing import NewType

from ._sdl3 import ffi as ffi  # type: ignore[import-not-found]
from ._sdl3 import lib as _lib

SDL_Window = NewType('SDL_Window', object)
SDL_Surface = NewType('SDL_Surface', object)
SDL_Renderer = NewType('SDL_Renderer', object)
SDL_Texture = NewType('SDL_Texture', object)

SDL_BLENDMODE_NONE = int(_lib.SDL_BLENDMODE_NONE)
SDL_BLENDMODE_BLEND_PREMULTIPLIED = int(_lib.SDL_BLENDMODE_BLEND_PREMULTIPLIED)
SDL_BUTTON_LEFT = int(_lib.SDL_BUTTON_LEFT)
SDL_EVENT_KEY_DOWN = int(_lib.SDL_EVENT_KEY_DOWN)
SDL_EVENT_KEY_UP = int(_lib.SDL_EVENT_KEY_UP)
SDL_EVENT_MOUSE_BUTTON_DOWN = int(_lib.SDL_EVENT_MOUSE_BUTTON_DOWN)
SDL_EVENT_MOUSE_BUTTON_UP = int(_lib.SDL_EVENT_MOUSE_BUTTON_UP)
SDL_EVENT_MOUSE_MOTION = int(_lib.SDL_EVENT_MOUSE_MOTION)
SDL_EVENT_MOUSE_WHEEL = int(_lib.SDL_EVENT_MOUSE_WHEEL)
SDL_EVENT_QUIT = int(_lib.SDL_EVENT_QUIT)
SDL_EVENT_TEXT_INPUT = int(_lib.SDL_EVENT_TEXT_INPUT)
SDL_EVENT_WINDOW_CLOSE_REQUESTED = int(_lib.SDL_EVENT_WINDOW_CLOSE_REQUESTED)
SDL_EVENT_WINDOW_EXPOSED = int(_lib.SDL_EVENT_WINDOW_EXPOSED)
SDL_EVENT_WINDOW_FIRST = int(_lib.SDL_EVENT_WINDOW_FIRST)
SDL_EVENT_WINDOW_FOCUS_GAINED = int(_lib.SDL_EVENT_WINDOW_FOCUS_GAINED)
SDL_EVENT_WINDOW_FOCUS_LOST = int(_lib.SDL_EVENT_WINDOW_FOCUS_LOST)
SDL_EVENT_WINDOW_LAST = int(_lib.SDL_EVENT_WINDOW_LAST)
SDL_EVENT_WINDOW_MOUSE_LEAVE = int(_lib.SDL_EVENT_WINDOW_MOUSE_LEAVE)
SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED = int(_lib.SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED)
SDL_EVENT_WINDOW_RESIZED = int(_lib.SDL_EVENT_WINDOW_RESIZED)
SDL_INIT_VIDEO = int(_lib.SDL_INIT_VIDEO)
SDL_MOUSEWHEEL_FLIPPED = int(_lib.SDL_MOUSEWHEEL_FLIPPED)
SDL_PIXELFORMAT_ARGB8888 = int(_lib.SDL_PIXELFORMAT_ARGB8888)
SDL_TEXTUREACCESS_STREAMING = int(_lib.SDL_TEXTUREACCESS_STREAMING)
SDL_WINDOW_HIDDEN = int(_lib.SDL_WINDOW_HIDDEN)
SDL_WINDOW_RESIZABLE = int(_lib.SDL_WINDOW_RESIZABLE)


def _bytes(value: str | bytes) -> bytes:
    return value.encode('utf-8') if isinstance(value, str) else value


def SDL_GetError() -> str:
    error = _lib.SDL_GetError()
    message = ffi.string(error).decode('utf-8', errors='replace') if error else ''
    return message or 'unknown SDL3 error'


def _require(result: object) -> None:
    if not result:
        raise RuntimeError(SDL_GetError())


def SDL_SetHint(name: str | bytes, value: str | bytes) -> None:
    _require(_lib.SDL_SetHint(_bytes(name), _bytes(value)))


def SDL_Init(flags: int) -> None:
    _require(_lib.SDL_Init(flags))


def SDL_QuitSubSystem(flags: int) -> None:
    _lib.SDL_QuitSubSystem(flags)


def SDL_CreateWindow(title: str | bytes, width: int, height: int, flags: int) -> SDL_Window:
    window = _lib.SDL_CreateWindow(_bytes(title), width, height, flags)
    _require(window)
    return SDL_Window(window)


def SDL_DestroyWindow(window: SDL_Window) -> None:
    _lib.SDL_DestroyWindow(window)


def SDL_ShowWindow(window: SDL_Window) -> None:
    _require(_lib.SDL_ShowWindow(window))


def SDL_GetWindowID(window: SDL_Window) -> int:
    window_id = int(_lib.SDL_GetWindowID(window))
    _require(window_id)
    return window_id


def SDL_GetWindowPosition(window: SDL_Window) -> tuple[int, int]:
    x = ffi.new('int *')
    y = ffi.new('int *')
    _require(_lib.SDL_GetWindowPosition(window, x, y))
    return int(x[0]), int(y[0])


def SDL_SetWindowPosition(window: SDL_Window, x: int, y: int) -> None:
    _require(_lib.SDL_SetWindowPosition(window, x, y))


def SDL_GetWindowSize(window: SDL_Window) -> tuple[int, int]:
    width = ffi.new('int *')
    height = ffi.new('int *')
    _require(_lib.SDL_GetWindowSize(window, width, height))
    return int(width[0]), int(height[0])


def SDL_GetWindowSizeInPixels(window: SDL_Window) -> tuple[int, int]:
    width = ffi.new('int *')
    height = ffi.new('int *')
    _require(_lib.SDL_GetWindowSizeInPixels(window, width, height))
    return int(width[0]), int(height[0])


def SDL_SetWindowSize(window: SDL_Window, width: int, height: int) -> None:
    _require(_lib.SDL_SetWindowSize(window, width, height))


def SDL_SetWindowParent(window: SDL_Window, parent: SDL_Window) -> None:
    _require(_lib.SDL_SetWindowParent(window, parent))


def SDL_GetWindowBordersSize(window: SDL_Window) -> tuple[int, int, int, int]:
    top = ffi.new('int *')
    left = ffi.new('int *')
    bottom = ffi.new('int *')
    right = ffi.new('int *')
    _require(_lib.SDL_GetWindowBordersSize(window, top, left, bottom, right))
    return int(top[0]), int(left[0]), int(bottom[0]), int(right[0])


def SDL_StartTextInput(window: SDL_Window) -> None:
    _require(_lib.SDL_StartTextInput(window))


def SDL_StopTextInput(window: SDL_Window) -> None:
    _require(_lib.SDL_StopTextInput(window))


def SDL_SetClipboardText(text: str | bytes) -> None:
    _require(_lib.SDL_SetClipboardText(_bytes(text)))


def SDL_GetClipboardText() -> str:
    value = _lib.SDL_GetClipboardText()
    _require(value)
    try:
        return str(ffi.string(value).decode('utf-8'))
    finally:
        _lib.SDL_free(value)


def SDL_GetWindowSurface(window: SDL_Window) -> SDL_Surface:
    surface = _lib.SDL_GetWindowSurface(window)
    _require(surface)
    return SDL_Surface(surface)


def SDL_UpdateWindowSurface(window: SDL_Window) -> None:
    _require(_lib.SDL_UpdateWindowSurface(window))


def SDL_CreateSurfaceFrom(
    width: int, height: int, pixel_format: int, pixels: object, pitch: int
) -> SDL_Surface:
    surface = _lib.SDL_CreateSurfaceFrom(width, height, pixel_format, pixels, pitch)
    _require(surface)
    return SDL_Surface(surface)


def SDL_DestroySurface(surface: SDL_Surface) -> None:
    _lib.SDL_DestroySurface(surface)


def SDL_SetSurfaceBlendMode(surface: SDL_Surface, blend_mode: int) -> None:
    _require(_lib.SDL_SetSurfaceBlendMode(surface, blend_mode))


def SDL_BlitSurface(src: SDL_Surface, srcrect: object, dst: SDL_Surface, dstrect: object) -> None:
    _require(_lib.SDL_BlitSurface(src, srcrect, dst, dstrect))


def SDL_MapSurfaceRGB(surface: SDL_Surface, r: int, g: int, b: int) -> int:
    return int(_lib.SDL_MapSurfaceRGB(surface, r, g, b))


def SDL_FillSurfaceRects(
    surface: SDL_Surface, rects: list[tuple[int, int, int, int]], color: int
) -> None:
    _require(_lib.SDL_FillSurfaceRects(surface, ffi.new('SDL_Rect[]', rects), len(rects), color))


def SDL_CreateRenderer(window: SDL_Window, name: str | bytes | None = None) -> SDL_Renderer:
    renderer = _lib.SDL_CreateRenderer(window, ffi.NULL if name is None else _bytes(name))
    _require(renderer)
    return SDL_Renderer(renderer)


def SDL_DestroyRenderer(renderer: SDL_Renderer) -> None:
    _lib.SDL_DestroyRenderer(renderer)


def SDL_CreateTexture(
    renderer: SDL_Renderer,
    pixel_format: int,
    access: int,
    width: int,
    height: int,
) -> SDL_Texture:
    texture = _lib.SDL_CreateTexture(renderer, pixel_format, access, width, height)
    _require(texture)
    return SDL_Texture(texture)


def SDL_DestroyTexture(texture: SDL_Texture) -> None:
    _lib.SDL_DestroyTexture(texture)


def SDL_SetTextureBlendMode(texture: SDL_Texture, blend_mode: int) -> None:
    _require(_lib.SDL_SetTextureBlendMode(texture, blend_mode))


def SDL_UpdateTexture(texture: SDL_Texture, rect: object, pixels: object, pitch: int) -> None:
    _require(_lib.SDL_UpdateTexture(texture, rect, pixels, pitch))


def SDL_RenderTexture(
    renderer: SDL_Renderer, texture: SDL_Texture, source: object, destination: object
) -> None:
    _require(_lib.SDL_RenderTexture(renderer, texture, source, destination))


def SDL_SetRenderDrawColor(
    renderer: SDL_Renderer,
    red: int,
    green: int,
    blue: int,
    alpha: int,
) -> None:
    _require(_lib.SDL_SetRenderDrawColor(renderer, red, green, blue, alpha))


def SDL_RenderRect(renderer: SDL_Renderer, rect: object) -> None:
    _require(_lib.SDL_RenderRect(renderer, rect))


def SDL_RenderPresent(renderer: SDL_Renderer) -> None:
    _require(_lib.SDL_RenderPresent(renderer))


def SDL_PollEvent(event: object) -> bool:
    return bool(_lib.SDL_PollEvent(event))


def SDL_WaitEvent(event: object) -> None:
    _require(_lib.SDL_WaitEvent(event))


def SDL_WaitEventTimeout(event: object, timeout_ms: int) -> bool:
    return bool(_lib.SDL_WaitEventTimeout(event, timeout_ms))


def SDL_PushEvent(event: object) -> None:
    _require(_lib.SDL_PushEvent(event))


__all__ = [name for name in globals() if name == 'ffi' or name.startswith('SDL_')]
