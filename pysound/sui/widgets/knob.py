from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import cairo

from ..events import Event, EventMask, EventType, PointerEvent, WindowEvent
from ..styles import KnobStyle
from ..theme import StyleOverrides
from ..types import Rect, Size
from . import SizeDef, Widget, draw_box

_ARC_RADIUS_RATIO = 0.86
_ARC_WIDTH_RATIO = 0.12
_DISC_RADIUS_RATIO = 0.65


class Knob(Widget):
    style_name = 'knob'
    event_mask = EventMask.HOVER | EventMask.POINTER_MOVE
    style: KnobStyle
    hovered_style: KnobStyle
    pressed_style: KnobStyle
    disabled_style: KnobStyle

    def __init__(
        self,
        *,
        from_: float = 0.0,
        to: float = 1.0,
        value: float = 0.0,
        step: float | None = None,
        size: float | None = None,
        action: Callable[[Knob], None] | None = None,
        format_value: Callable[[float], str] | None = None,
        style: StyleOverrides | None = None,
        minsize: SizeDef = None,
    ) -> None:
        super().__init__(style=style, minsize=minsize)
        if not (math.isfinite(from_) and math.isfinite(to) and from_ != to):
            raise ValueError('knob requires a finite, non-empty range')
        if step is not None and (not math.isfinite(step) or step <= 0):
            raise ValueError('step must be positive and finite')
        self.from_, self.to, self.step = from_, to, step
        self._diameter = size
        self.action = action
        self.format_value = format_value
        self._drag: tuple[float, float] | None = None
        self._value = self._clamp(value)

    def _resolve_style(self) -> None:
        name = self.style_name
        patches = {name: self._style_overrides}
        self.style = self.theme.resolve(name, KnobStyle, patches=patches)
        self.hovered_style = self.theme.resolve(f'{name}:hovered', KnobStyle, patches=patches)
        self.pressed_style = self.theme.resolve(f'{name}:pressed', KnobStyle, patches=patches)
        self.disabled_style = self.theme.resolve(f'{name}:disabled', KnobStyle, patches=patches)

    def content_size(self) -> Size:
        label_height = self.style.content.font.line_height()
        diameter = self.style.size if self._diameter is None else self._diameter
        label_top = self._label_top_ratio() * diameter / 2 + self.style.label_gap
        return diameter, label_top + label_height

    def _label_top_ratio(self) -> float:
        half_span = math.radians(self.style.arc_span) / 2
        arc_bottom = -math.cos(half_span) * _ARC_RADIUS_RATIO + _ARC_WIDTH_RATIO / 2
        return 1 + max(_DISC_RADIUS_RATIO, arc_bottom)

    def _format_value(self) -> str:
        if self.format_value is not None:
            return self.format_value(self.value)
        if abs(self.value) > 9999:
            return str(round(self.value))
        return f'{self.value:.4g}'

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
        low, high = sorted((self.from_, self.to))
        if self.step is not None and low < value < high:
            value = self.from_ + round((value - self.from_) / self.step) * self.step
        return max(low, min(high, value))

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
                    start_value + (start_y - event.root_y) * (self.to - self.from_) / 120
                )
                event.handle()
            elif self.enabled and event.type is EventType.WHEEL and event.wheel_y:
                increment = self.step or abs(self.to - self.from_) / 50
                self._change(self.value + event.wheel_y * increment)
                event.handle()

    def draw(self, context: cairo.Context[Any], damage: Rect) -> None:
        state = self.style
        if not self.enabled:
            state = self.disabled_style
        elif self._drag is not None:
            state = self.pressed_style
        elif self.hovered:
            state = self.hovered_style
        draw_box(context, state, Rect(0, 0, self.bounds.width, self.bounds.height))

        bounds = self.content_bounds()
        content = state.content
        font = content.font
        label_height = font.line_height()
        x = bounds.x + bounds.width / 2
        label_top_ratio = self._label_top_ratio()
        label_gap = self.style.label_gap
        dial_height = bounds.height - label_height - label_gap
        radius = min(bounds.width / 2, dial_height / label_top_ratio)
        y = bounds.y + radius
        if radius <= 0:
            return
        span = math.radians(self.style.arc_span)
        start = (3 * math.pi - span) / 2
        end = start + span
        angle = start + (end - start) * (self.value - self.from_) / (self.to - self.from_)
        context.set_line_width(radius * _ARC_WIDTH_RATIO)
        context.set_line_cap(cairo.LINE_CAP_ROUND)
        context.set_source_rgba(*state.track)
        context.arc(x, y, radius * _ARC_RADIUS_RATIO, start, end)
        context.stroke()
        context.set_source_rgba(*state.fill)
        context.arc(x, y, radius * _ARC_RADIUS_RATIO, start, angle)
        context.stroke()
        context.arc(x, y, radius * _DISC_RADIUS_RATIO, 0, math.tau)
        context.fill()
        context.set_source_rgba(*state.indicator)
        context.move_to(x + math.cos(angle) * radius * 0.28, y + math.sin(angle) * radius * 0.28)
        context.line_to(x + math.cos(angle) * radius * 0.47, y + math.sin(angle) * radius * 0.47)
        context.stroke()

        text = self._format_value()
        font.apply(context)
        context.set_source_rgba(*content.color)
        baseline = bounds.y + radius * label_top_ratio + label_gap + font.baseline(label_height)
        context.move_to(x - font.text_width(text) / 2, baseline)
        context.show_text(text)
