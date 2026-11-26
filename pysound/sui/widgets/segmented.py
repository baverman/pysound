from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import cairo

from ..layout import Auto
from ..styles import Color, StyleOverrides
from ..types import Rect
from . import Button, _rounded_rectangle
from .grid import Grid


@dataclass(frozen=True)
class _SelectorStyle:
    bg: Color
    unselected_hover: Color
    unselected_text: Color


class _Segment(Button):
    selected = False

    def draw(self, context: cairo.Context[Any], damage: Rect) -> None:
        width, height = self.bounds.width, self.bounds.height
        enabled = self.enabled and self.parent.enabled
        state = self._state_style() if enabled else self.disabled_style
        bg: Color | None
        if self.selected:
            bg, fg = state.bg, state.content.color
        else:
            style = cast(SegmentedSelector, self.parent).style
            bg = style.unselected_hover if enabled and self.hovered else None
            fg = style.unselected_text if enabled else state.content.color
        if bg is not None and width > 2 and height > 2:
            _rounded_rectangle(context, 1, 1, width - 2, height - 2, 4)
            context.set_source_rgba(*bg)
            context.fill()
        font = state.content.font
        font.apply(context)
        context.set_source_rgba(*fg)
        x = (width - font.text_width(self.text)) / 2
        context.move_to(x, font.baseline(height))
        context.show_text(self.text)


class SegmentedSelector(Grid):
    style: _SelectorStyle

    def __init__(
        self,
        choices: Sequence[str],
        *,
        selected: int = 0,
        orientation: Literal['horizontal', 'vertical'] = 'horizontal',
        action: Callable[[SegmentedSelector], None] | None = None,
        style: StyleOverrides | None = None,
    ) -> None:
        if not 0 <= selected < len(choices):
            raise ValueError('selected index must refer to a choice')
        if orientation not in ('horizontal', 'vertical'):
            raise ValueError('invalid selector orientation')
        self.action = action
        self._selected = selected
        self._segments = tuple(_Segment(text, action=self._choose, style=style) for text in choices)
        self._segments[selected].selected = True
        vertical = orientation == 'vertical'
        super().__init__(
            *self._segments,
            columns=[Auto()] * (1 if vertical else len(choices)),
            rows=[Auto()] * (len(choices) if vertical else 1),
            padding=2,
        )

    def _resolve_style(self) -> None:
        self.style = self.theme.resolve('segmented', _SelectorStyle)

    def draw(self, context: cairo.Context[Any], damage: Rect) -> None:
        if min(self.bounds.width, self.bounds.height) <= 0:
            return
        _rounded_rectangle(context, 0, 0, self.bounds.width, self.bounds.height, 6)
        context.set_source_rgba(*self.style.bg)
        context.fill()
        super().draw(context, damage)

    @property
    def selected(self) -> int:
        return self._selected

    @selected.setter
    def selected(self, index: int) -> None:
        if not 0 <= index < len(self._segments):
            raise ValueError('selected index must refer to a choice')
        if index != self._selected:
            old, new = self._segments[self._selected], self._segments[index]
            self._selected = index
            old.selected = False
            new.selected = True
            old.invalidate_paint()
            new.invalidate_paint()

    def _choose(self, button: Button) -> None:
        index = next(index for index, segment in enumerate(self._segments) if segment is button)
        if self.enabled and index != self.selected:
            self.selected = index
            if self.action is not None:
                self.action(self)
