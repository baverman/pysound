from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import cairo

from ..styles import Color, FrameStyle, StyleOverrides, Theme, merge_style
from ..types import Padding, Rect
from . import ContentWidget, Widget, _Font, _rounded_rectangle


class Frame(ContentWidget):
    style: FrameStyle[Color]
    _font: _Font

    def __init__(
        self,
        content: Widget,
        *,
        label: str = '',
        style: StyleOverrides | None = None,
        theme: Theme | None = None,
    ) -> None:
        super().__init__(content, style=style, theme=theme)
        self._label = label

    def _resolve_style(self) -> None:
        self.style = merge_style(self.theme.frame, self._style_overrides, self.theme)
        self._font = _Font(self.style.font)

    @property
    def _content_insets(self) -> Padding:
        padding = self.style.padding
        top = max(self.style.border_width, padding.top, math.ceil(self._font.line_height()) + 4)
        return replace(padding, top=top)

    def draw(self, context: cairo.Context[Any], damage: Rect) -> None:
        self._draw_frame(context)
        super().draw(context, damage)

    def _draw_frame(self, context: cairo.Context[Any]) -> None:
        width, height = self.bounds.width, self.bounds.height
        stroke = self.style.border_width
        inset = stroke / 2
        line_height = self._font.line_height()
        border_y = max(inset, line_height / 2)
        if width <= stroke or height <= border_y + inset:
            return

        label_x = self.style.padding.left + 4
        label_right = width - max(inset + self.style.border_radius, self.style.padding.right)
        has_label = bool(self._label) and label_right > label_x
        _rounded_rectangle(
            context,
            inset,
            border_y,
            width - stroke,
            height - border_y - inset,
            self.style.border_radius,
        )
        context.set_source_rgba(*self.style.bg)
        if stroke > 0:
            context.fill_preserve()
            self._stroke_border(context, border_y, label_right if has_label else None)
        else:
            context.fill()

        if has_label:
            context.save()
            context.rectangle(label_x, 0, label_right - label_x, line_height)
            context.clip()
            self._font.apply(context)
            context.set_source_rgba(*self.style.fg)
            context.move_to(label_x, self._font.baseline(line_height))
            context.show_text(self._label)
            context.restore()

    def _stroke_border(
        self, context: cairo.Context[Any], border_y: float, label_right: float | None
    ) -> None:
        context.save()
        if label_right is not None:
            # Leave a gap in the stroke without erasing the fill beneath it.
            border = context.copy_path()
            context.new_path()
            width, height = self.bounds.width, self.bounds.height
            start = min(width, self.style.padding.left)
            end = min(label_right + 4, start + self._font.text_width(self._label) + 8)
            gap_height = min(height, border_y + self.style.border_width)
            context.rectangle(0, 0, width, height)
            context.rectangle(start, 0, end - start, gap_height)
            context.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
            context.clip()
            context.append_path(border)
        context.set_source_rgba(*self.style.border)
        context.set_line_width(self.style.border_width)
        context.stroke()
        context.restore()
