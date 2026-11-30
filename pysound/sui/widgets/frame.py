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
    def _label_height(self) -> float:
        if not self._label:
            return 0.0
        return math.ceil(self.style.content.font.line_height())

    @property
    def _panel_top(self) -> float:
        if not self._label:
            return 0.0
        return self._label_height + self.style.gap

    def content_size(self) -> Size:
        width, height = self._content.size
        if self._label:
            padding = self.style.padding
            label_width = self.style.content.font.text_width(self._label)
            width = max(width, label_width - padding.left - padding.right)
        return width, height + self._panel_top

    def content_bounds(self) -> Rect:
        padding = self.style.padding
        content_top = self._panel_top + padding.top
        return Rect(
            padding.left,
            content_top,
            max(0.0, self.bounds.width - padding.left - padding.right),
            max(0.0, self.bounds.height - content_top - padding.bottom),
        )

    def draw(self, context: cairo.Context[Any], damage: Rect) -> None:
        panel_top = self._panel_top
        draw_box(
            context,
            self.style,
            Rect(0, panel_top, self.bounds.width, max(0.0, self.bounds.height - panel_top)),
        )
        if self._label:
            font = self.style.content.font
            font.apply(context)
            context.set_source_rgba(*self.style.content.color)
            context.move_to(0, font.baseline(self._label_height))
            context.show_text(self._label)
        self._draw_children(context, damage)
