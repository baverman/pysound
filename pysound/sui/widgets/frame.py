from __future__ import annotations

import math
from typing import Any

import cairo

from ..layout import AlignDef
from ..styles import FrameStyle
from ..theme import StyleOverrides
from ..types import Rect, Size
from . import Panel, SizeDef, Widget, draw_box


class Frame(Panel):
    style_name = 'frame'
    style: FrameStyle

    def __init__(
        self,
        content: Widget,
        *,
        label: str = '',
        align: AlignDef = None,
        style: StyleOverrides | None = None,
        minsize: SizeDef = None,
    ) -> None:
        super().__init__(content, align=align, style=style, minsize=minsize)
        self._label = label

    def _resolve_style(self) -> None:
        self.style = self.theme.resolve(
            self.style_name, FrameStyle, patches={self.style_name: self._style_overrides}
        )

    @property
    def _content_top(self) -> float:
        return max(
            self.style.padding.top,
            self.style.border.width,
            math.ceil(self.style.content.font.line_height()) + 4,
        )

    def content_size(self) -> Size:
        width, height = self._content.size
        return width, height + self._content_top - self.style.padding.top

    def content_bounds(self) -> Rect:
        padding = self.style.padding
        return Rect(
            padding.left,
            self._content_top,
            max(0.0, self.bounds.width - padding.left - padding.right),
            max(0.0, self.bounds.height - self._content_top - padding.bottom),
        )

    def draw(self, context: cairo.Context[Any], damage: Rect) -> None:
        font = self.style.content.font
        line_height = font.line_height()
        label_x = self.style.padding.left + 4
        label_width = font.text_width(self._label)
        border_top = max(self.style.border.width / 2, line_height / 2)
        gap = (self.style.padding.left, label_x + label_width + 4) if self._label else None
        draw_box(
            context,
            self.style,
            Rect(0, 0, self.bounds.width, self.bounds.height),
            border_top=border_top,
            border_gap=gap,
        )
        if self._label:
            font.apply(context)
            context.set_source_rgba(*self.style.content.color)
            context.move_to(label_x, font.baseline(line_height))
            context.show_text(self._label)
        self._draw_children(context, damage)
