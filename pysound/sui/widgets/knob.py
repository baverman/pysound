from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import cairo

from ..events import Event, EventMask, EventType, PointerEvent, WindowEvent
from ..styles import KnobStyle, StyleOverrides
from ..types import Rect, Size
from . import Widget


class Knob(Widget):
    event_mask = EventMask.HOVER | EventMask.POINTER_MOVE
    style: KnobStyle
    hovered_style: KnobStyle
    pressed_style: KnobStyle
    disabled_style: KnobStyle

    def __init__(
        self,
        *,
        minimum: float = 0.0,
        maximum: float = 1.0,
        value: float = 0.0,
        step: float | None = None,
        action: Callable[[Knob], None] | None = None,
        style: StyleOverrides | None = None,
    ) -> None:
        super().__init__(style=style)
        if not (math.isfinite(minimum) and math.isfinite(maximum) and minimum < maximum):
            raise ValueError('knob requires a finite, increasing range')
        if step is not None and (not math.isfinite(step) or step <= 0):
            raise ValueError('step must be positive and finite')
        self.minimum, self.maximum, self.step = minimum, maximum, step
        self.action = action
        self._drag: tuple[float, float] | None = None
        self._value = self._clamp(value)

    def _resolve_style(self) -> None:
        patches = {'knob': self._style_overrides}
        schema = KnobStyle
        self.style = self.theme.resolve('knob', schema, patches=patches)
        self.hovered_style = self.theme.resolve('knob:hovered', schema, patches=patches)
        self.pressed_style = self.theme.resolve('knob:pressed', schema, patches=patches)
        self.disabled_style = self.theme.resolve('knob:disabled', schema, patches=patches)

    @property
    def size(self) -> Size:
        return 72, 72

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

    def _change(self, value: float) -> None:
        before = self.value
        self.value = value
        if self.value != before and self.action is not None:
            self.action(self)

    def _end_drag(self) -> None:
        if self._drag is not None:
            self._drag = None
            self.invalidate_paint()

    def default_action(self, event: Event) -> None:
        if isinstance(event, WindowEvent) and event.type is EventType.FOCUS_LOST:
            self._end_drag()
        elif isinstance(event, PointerEvent):
            if event.type is EventType.POINTER_UP and event.button == 1 and self._drag is not None:
                self._end_drag()
                event.release_pointer()
                event.handle()
            elif self.enabled and event.type is EventType.POINTER_DOWN and event.button == 1:
                self._drag = event.root_y, self.value
                event.take_focus()
                event.capture_pointer()
                self.invalidate_paint()
                event.handle()
            elif self.enabled and event.type is EventType.POINTER_MOVE and self._drag is not None:
                start_y, start_value = self._drag
                self._change(
                    start_value + (start_y - event.root_y) * (self.maximum - self.minimum) / 120
                )
                event.handle()
            elif self.enabled and event.type is EventType.WHEEL and event.wheel_y:
                increment = self.step or (self.maximum - self.minimum) / 50
                self._change(self.value + event.wheel_y * increment)
                event.handle()

    def draw(self, context: cairo.Context[Any], damage: Rect) -> None:
        x, y = self.bounds.width / 2, self.bounds.height / 2
        radius = min(x, y)
        if radius <= 0:
            return
        start, end = math.radians(135), math.radians(405)
        angle = start + (end - start) * (self.value - self.minimum) / (self.maximum - self.minimum)
        state = self.style
        if not self.enabled:
            state = self.disabled_style
        elif self._drag is not None:
            state = self.pressed_style
        elif self.hovered:
            state = self.hovered_style
        context.set_line_width(radius * 0.12)
        context.set_line_cap(cairo.LINE_CAP_ROUND)
        context.set_source_rgba(*state.track)
        context.arc(x, y, radius * 0.86, start, end)
        context.stroke()
        context.set_source_rgba(*state.fill)
        context.arc(x, y, radius * 0.86, start, angle)
        context.stroke()
        context.arc(x, y, radius * 0.65, 0, math.tau)
        context.fill()
        context.set_source_rgba(*state.indicator)
        context.move_to(x + math.cos(angle) * radius * 0.28, y + math.sin(angle) * radius * 0.28)
        context.line_to(x + math.cos(angle) * radius * 0.47, y + math.sin(angle) * radius * 0.47)
        context.stroke()
