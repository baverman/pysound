from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal

import cairo

from ..events import Event, EventMask, EventType, PointerEvent, WindowEvent
from ..styles import SliderStyle
from ..theme import StyleOverrides
from ..types import Rect, Size
from . import Label, SizeDef, Widget, draw_box, resolve_size


class _ValueLabel(Label):
    style_name = 'value_label'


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
        from_: float = 0.0,
        to: float = 1.0,
        value: float = 0.0,
        step: float | None = None,
        orientation: Literal['horizontal', 'vertical'] = 'horizontal',
        size: SizeDef = None,
        action: Callable[[Slider], None] | None = None,
        value_label: Callable[[float], str] | None = None,
        style: StyleOverrides | None = None,
        minsize: SizeDef = None,
    ) -> None:
        super().__init__(style=style, minsize=minsize)
        if not (math.isfinite(from_) and math.isfinite(to) and from_ != to):
            raise ValueError('slider requires a finite, non-empty range')
        if step is not None and (not math.isfinite(step) or step <= 0):
            raise ValueError('step must be positive and finite')
        if orientation not in ('horizontal', 'vertical'):
            raise ValueError('invalid slider orientation')
        self.from_, self.to, self.step = from_, to, step
        self.orientation = orientation
        self.preferred_axis = 1 if orientation == 'vertical' else 0
        self._size = size
        self.action = action
        self.value_label = value_label
        self._label: Label | None = None
        self._dragging = False
        self._value = self._clamp(value)

    def _resolve_style(self) -> None:
        name = self.style_name
        patches = {name: self._style_overrides}
        self.style = self.theme.resolve(name, SliderStyle, patches=patches)
        self.hovered_style = self.theme.resolve(f'{name}:hovered', SliderStyle, patches=patches)
        self.pressed_style = self.theme.resolve(f'{name}:pressed', SliderStyle, patches=patches)
        self.disabled_style = self.theme.resolve(f'{name}:disabled', SliderStyle, patches=patches)

    def content_size(self) -> Size:
        fallback = (
            self.style.vertical_size
            if self.orientation == 'vertical'
            else self.style.horizontal_size
        )
        return resolve_size(
            self._size, fallback, preferred_axis=1 if self.orientation == 'vertical' else 0
        )

    @property
    def value(self) -> float:
        return self._value

    @value.setter
    def value(self, value: float) -> None:
        value = self._clamp(value)
        if value != self._value:
            self._value = value
            self.invalidate_paint()
            if self._label is not None and self.value_label is not None:
                self._label.text = self.value_label(value)
                self._position_label(self._label)

    def _clamp(self, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError('value must be finite')
        low, high = sorted((self.from_, self.to))
        if self.step is not None and low < value < high:
            value = self.from_ + round((value - self.from_) / self.step) * self.step
        return max(low, min(high, value))

    def _change(self, value: float) -> None:
        before = self.value
        self.value = value
        if self.value != before and self.action is not None:
            self.action(self)

    def _geometry(self, style: SliderStyle) -> tuple[float, float, float, float, float]:
        bounds = self.content_bounds()
        vertical = self.orientation == 'vertical'
        breadth = bounds.width if vertical else bounds.height
        radius = min(style.thumb_radius, breadth / 2)
        cap = min(style.track_width, radius * 2) / 2
        first = bounds.y if vertical else bounds.x
        last = bounds.y + bounds.height if vertical else bounds.x + bounds.width
        track_start = first + cap
        track_end = last - cap
        thumb_start = first + radius
        thumb_end = last - radius
        center = (bounds.x if vertical else bounds.y) + breadth / 2
        return track_start, track_end, thumb_start, thumb_end, center

    def _update_from_pointer(self, event: PointerEvent) -> None:
        _, _, start, end, _ = self._geometry(self.pressed_style)
        if end <= start:
            return
        fraction = (event.y - start if self.orientation == 'vertical' else event.x - start) / (
            end - start
        )
        if self.orientation == 'vertical':
            fraction = 1 - fraction
        self._change(self.from_ + fraction * (self.to - self.from_))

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
                if self.value_label is not None and self._label is None and self._dragging:
                    self._label = _ValueLabel(self.value_label(self.value))
                    self.show_floating(self._label, 0, 0)
                    self._position_label(self._label)
                event.handle()
            elif self.enabled and event.type is EventType.POINTER_MOVE and self._dragging:
                self._update_from_pointer(event)
                event.handle()
            elif self.enabled and event.type is EventType.WHEEL and event.wheel_y:
                increment = self.step or abs(self.to - self.from_) / 50
                self._change(self.value + event.wheel_y * increment)
                event.handle()

    def _end_drag(self) -> None:
        if self._dragging:
            self._dragging = False
            if self._label is not None:
                self.hide_floating(self._label)
                self._label = None
            self.invalidate_paint()

    def layout(self, bounds: Rect) -> None:
        super().layout(bounds)
        if self._label is not None:
            self._position_label(self._label)

    def _thumb_position(self, start: float, end: float) -> float:
        fraction = (self.value - self.from_) / (self.to - self.from_)
        if self.orientation == 'vertical':
            fraction = 1 - fraction
        return start + fraction * (end - start)

    def _position_label(self, label: Label) -> None:
        root, ox, oy = self._window_origin()
        width, height = label.size
        _, _, start, end, _ = self._geometry(self.pressed_style)
        position = self._thumb_position(start, end)
        if self.orientation == 'vertical':
            x, y = self.bounds.width + 4, position - height / 2
            if ox + x + width > root.bounds.width:
                x = -width - 4
        else:
            x, y = position - width / 2, -height - 4
            if oy + y < 0:
                y = self.bounds.height + 4
        x = max(0, min(ox + x, root.bounds.width - width)) - ox
        y = max(0, min(oy + y, root.bounds.height - height)) - oy
        self.move_floating(label, x, y)

    def draw(self, context: cairo.Context[Any], damage: Rect) -> None:
        state = self.style
        if not self.enabled:
            state = self.disabled_style
        elif self._dragging:
            state = self.pressed_style
        elif self.hovered:
            state = self.hovered_style
        draw_box(context, state, Rect(0, 0, self.bounds.width, self.bounds.height))
        track_start, track_end, thumb_start, thumb_end, center = self._geometry(state)
        position = self._thumb_position(thumb_start, thumb_end)
        vertical = self.orientation == 'vertical'
        first = (center, track_end) if vertical else (track_start, center)
        last = (center, track_start) if vertical else (track_end, center)
        thumb = (center, position) if vertical else (position, center)
        bounds = self.content_bounds()
        radius = max(0.0, min(state.thumb_radius, bounds.width / 2, bounds.height / 2))
        context.set_line_cap(cairo.LINE_CAP_ROUND)
        context.set_line_width(min(state.track_width, radius * 2))
        context.set_source_rgba(*state.track)
        context.move_to(*first)
        context.line_to(*last)
        context.stroke()
        context.set_source_rgba(*state.fill)
        context.move_to(*first)
        context.line_to(*thumb)
        context.stroke()
        context.set_source_rgba(*state.indicator)
        context.arc(*thumb, radius, 0, math.tau)
        context.fill()
