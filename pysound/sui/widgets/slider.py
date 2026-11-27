from __future__ import annotations

import math
from collections.abc import Callable
from functools import cached_property
from typing import Any, Literal

import cairo

from ..events import Event, EventMask, EventType, PointerEvent, WindowEvent
from ..styles import SliderStyle, StyleOverrides
from ..types import Rect, Size
from . import Widget

_DEFAULT_HORIZONTAL_SIZE: Size = (160, 24)
_DEFAULT_VERTICAL_SIZE: Size = (24, 120)


class Slider(Widget):
    style_name = 'slider'
    event_mask = EventMask.HOVER | EventMask.POINTER_MOVE
    style: SliderStyle
    hovered_style: SliderStyle
    pressed_style: SliderStyle
    disabled_style: SliderStyle

    def __init__(
        self,
        *,
        minimum: float = 0.0,
        maximum: float = 1.0,
        value: float = 0.0,
        step: float | None = None,
        orientation: Literal['horizontal', 'vertical'] = 'horizontal',
        size: int | Size | None = None,
        action: Callable[[Slider], None] | None = None,
        style: StyleOverrides | None = None,
    ) -> None:
        super().__init__(style=style)
        if not (math.isfinite(minimum) and math.isfinite(maximum) and minimum < maximum):
            raise ValueError('slider requires a finite, increasing range')
        if step is not None and (not math.isfinite(step) or step <= 0):
            raise ValueError('step must be positive and finite')
        if orientation not in ('horizontal', 'vertical'):
            raise ValueError('invalid slider orientation')
        self.minimum, self.maximum, self.step = minimum, maximum, step
        self.orientation = orientation
        vertical = orientation == 'vertical'
        default_size = _DEFAULT_VERTICAL_SIZE if vertical else _DEFAULT_HORIZONTAL_SIZE
        if size is None:
            size = default_size
        elif isinstance(size, int):
            size = (default_size[0], size) if vertical else (size, default_size[1])
        self._size = size
        self.action = action
        self._dragging = False
        self._value = self._clamp(value)

    def _resolve_style(self) -> None:
        name = self.style_name
        patches = {name: self._style_overrides}
        self.style = self.theme.resolve(name, SliderStyle, patches=patches)
        self.hovered_style = self.theme.resolve(f'{name}:hovered', SliderStyle, patches=patches)
        self.pressed_style = self.theme.resolve(f'{name}:pressed', SliderStyle, patches=patches)
        self.disabled_style = self.theme.resolve(f'{name}:disabled', SliderStyle, patches=patches)

    @cached_property
    def size(self) -> Size:
        return self._size

    @property
    def value(self) -> float:
        return self._value

    @value.setter
    def value(self, value: float) -> None:
        value = self._clamp(value)
        if value != self._value:
            self._value = value
            self.invalidate_paint()

    def _clamp(self, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError('value must be finite')
        if self.minimum < value < self.maximum and self.step is not None:
            value = self.minimum + round((value - self.minimum) / self.step) * self.step
        return max(self.minimum, min(self.maximum, value))

    def _track(self, style: SliderStyle) -> tuple[float, float, float]:
        vertical = self.orientation == 'vertical'
        length = self.bounds.height if vertical else self.bounds.width
        breadth = self.bounds.width if vertical else self.bounds.height
        radius = min(style.thumb_radius, length / 2, breadth / 2)
        return radius, length - radius, breadth / 2

    def _update_from_pointer(self, event: PointerEvent) -> None:
        start, end, _ = self._track(self.pressed_style)
        if end <= start:
            return
        fraction = (event.y - start if self.orientation == 'vertical' else event.x - start) / (
            end - start
        )
        if self.orientation == 'vertical':
            fraction = 1 - fraction
        before = self.value
        self.value = self.minimum + fraction * (self.maximum - self.minimum)
        if self.value != before and self.action is not None:
            self.action(self)

    def default_action(self, event: Event) -> None:
        if isinstance(event, WindowEvent) and event.type is EventType.FOCUS_LOST:
            self._end_drag()
        elif isinstance(event, PointerEvent):
            if event.type is EventType.POINTER_UP and event.button == 1 and self._dragging:
                self._end_drag()
                event.release_pointer()
                if self.enabled:
                    self._update_from_pointer(event)
                event.handle()
            elif self.enabled and event.type is EventType.POINTER_DOWN and event.button == 1:
                event.take_focus()
                event.capture_pointer()
                self._dragging = True
                self.invalidate_paint()
                self._update_from_pointer(event)
                event.handle()
            elif self.enabled and event.type is EventType.POINTER_MOVE and self._dragging:
                self._update_from_pointer(event)
                event.handle()

    def _end_drag(self) -> None:
        if self._dragging:
            self._dragging = False
            self.invalidate_paint()

    def draw(self, context: cairo.Context[Any], damage: Rect) -> None:
        state = self.style
        if not self.enabled:
            state = self.disabled_style
        elif self._dragging:
            state = self.pressed_style
        elif self.hovered:
            state = self.hovered_style
        start, end, center = self._track(state)
        fraction = (self.value - self.minimum) / (self.maximum - self.minimum)
        vertical = self.orientation == 'vertical'
        position = end - fraction * (end - start) if vertical else start + fraction * (end - start)
        first = (center, end) if vertical else (start, center)
        last = (center, start) if vertical else (end, center)
        thumb = (center, position) if vertical else (position, center)
        context.set_line_cap(cairo.LINE_CAP_ROUND)
        context.set_line_width(min(state.track_width, start * 2))
        context.set_source_rgba(*state.track)
        context.move_to(*first)
        context.line_to(*last)
        context.stroke()
        context.set_source_rgba(*state.fill)
        context.move_to(*first)
        context.line_to(*thumb)
        context.stroke()
        context.set_source_rgba(*state.indicator)
        context.arc(*thumb, start, 0, math.tau)
        context.fill()
