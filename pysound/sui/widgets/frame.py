from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import cairo

from ..styles import FrameStyle
from ..theme import StyleOverrides
from ..types import Padding, Rect
from . import ContentWidget, Widget, _rounded_rectangle


class Frame(ContentWidget):
    style_name = 'frame'
    style: FrameStyle

    def __init__(
        self,
        content: Widget,
        *,
        label: str = '',
        style: StyleOverrides | None = None,
    ) -> None:
        super().__init__(content, style=style)
        self._label = label

    def _resolve_style(self) -> None:
        self.style = self.theme.resolve(
            self.style_name, FrameStyle, patches={self.style_name: self._style_overrides}
        )

    @property
    def _content_insets(self) -> Padding:
        padding = self.style.padding
        top = max(
            self.style.border.width,
            padding.top,
            math.ceil(self.style.content.font.line_height()) + 4,
        )
        return replace(padding, top=top)

    def draw(self, context: cairo.Context[Any], damage: Rect) -> None:
        self._draw_frame(context)
        super().draw(context, damage)

    def _draw_frame(self, context: cairo.Context[Any]) -> None:
        width, height = self.bounds.width, self.bounds.height
        border = self.style.border
        stroke = border.width
        inset = stroke / 2
        font = self.style.content.font
        line_height = font.line_height()
        border_y = max(inset, line_height / 2)
        if width <= stroke or height <= border_y + inset:
            return

        label_x = self.style.padding.left + 4
        label_right = width - max(inset + border.radius, self.style.padding.right)
        has_label = bool(self._label) and label_right > label_x
        _rounded_rectangle(
            context,
            inset,
            border_y,
            width - stroke,
            height - border_y - inset,
            border.radius,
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
            font.apply(context)
            context.set_source_rgba(*self.style.content.color)
            context.move_to(label_x, font.baseline(line_height))
            context.show_text(self._label)
            context.restore()

    def _stroke_border(
        self, context: cairo.Context[Any], border_y: float, label_right: float | None
    ) -> None:
        border = self.style.border
        context.save()
        if label_right is not None:
            # Leave a gap in the stroke without erasing the fill beneath it.
            path = context.copy_path()
            context.new_path()
            width, height = self.bounds.width, self.bounds.height
            start = min(width, self.style.padding.left)
            end = min(label_right + 4, start + self.style.content.font.text_width(self._label) + 8)
            gap_height = min(height, border_y + border.width)
            context.rectangle(0, 0, width, height)
            context.rectangle(start, 0, end - start, gap_height)
            context.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
            context.clip()
            context.append_path(path)
        context.set_source_rgba(*border.color)
        context.set_line_width(border.width)
        context.stroke()
        context.restore()
