from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

from ..layout import Align
from ..styles import ButtonStyle, SegmentedSelectorStyle
from ..theme import StyleOverrides
from . import Button, SizeDef
from .grid import Cell, Grid


class _Segment(Button):
    style_name = 'segment'
    selected = False

    def _resolve_style(self) -> None:
        super()._resolve_style()
        name = f'{self.style_name}:selected'
        patches = {self.style_name: self._style_overrides}
        self._selected_style = self.theme.resolve(name, ButtonStyle, patches=patches)
        self._selected_hovered_style = self.theme.resolve(
            f'{name}:hovered', ButtonStyle, patches=patches
        )
        self._selected_pressed_style = self.theme.resolve(
            f'{name}:pressed', ButtonStyle, patches=patches
        )
        self._selected_disabled_style = self.theme.resolve(
            f'{name}:disabled', ButtonStyle, patches=patches
        )

    def _state_style(self) -> ButtonStyle:
        if not self.enabled or not self.parent.enabled:
            return self._selected_disabled_style if self.selected else self.disabled_style
        if not self.selected:
            return super()._state_style()
        if self.pressed:
            return self._selected_pressed_style
        if self.hovered:
            return self._selected_hovered_style
        return self._selected_style


class SegmentedSelector(Grid):
    style_name = 'segmented'
    style: SegmentedSelectorStyle

    def __init__(
        self,
        choices: Sequence[str],
        *,
        selected: int = 0,
        orientation: Literal['horizontal', 'vertical'] = 'horizontal',
        action: Callable[[SegmentedSelector], None] | None = None,
        style: StyleOverrides | None = None,
        minsize: SizeDef = None,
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
        cells = tuple(
            Cell(segment, align=(Align.STRETCH, Align.STRETCH)) for segment in self._segments
        )
        super().__init__(
            *cells,
            columns=1 if vertical else None,
            style=style,
            minsize=minsize,
        )

    def _resolve_style(self) -> None:
        self.style = self.theme.resolve(
            self.style_name,
            SegmentedSelectorStyle,
            patches={self.style_name: self._style_overrides},
        )
        self.column_gap = self.row_gap = self.style.gap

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
