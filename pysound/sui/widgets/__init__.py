from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from functools import cached_property
from typing import Any

import cairo

from ..events import Event, EventMask, EventType, KeyEvent, PointerEvent, WindowEvent
from ..styles import (
    ButtonStateStyle,
    ButtonStyle,
    Color,
    FontStyle,
    LabelStyle,
    StyleOverrides,
    Theme,
    merge_style,
)
from ..types import Padding, Rect, Size


class Widget:
    _sui_widget = True
    parent: Widget
    theme: Theme
    event_mask = EventMask.NONE  # Set on the widget class before building the tree.

    def __init__(
        self,
        *,
        style: StyleOverrides | None = None,
        theme: Theme | None = None,
    ) -> None:
        self.bounds = Rect(0.0, 0.0, 0.0, 0.0)
        self._visible = True
        self._enabled = True
        self._hovered = False
        self._theme_override = theme
        self._style_overrides = deepcopy(dict(style or {}))

    def _adopt(self, child: Widget) -> None:
        if 'parent' in child.__dict__:
            raise ValueError('widget already has a parent')
        child.parent = self
        ancestor: Widget | None = self
        while ancestor is not None:
            ancestor.__dict__.pop('_subtree_event_mask', None)
            ancestor = getattr(ancestor, 'parent', None)

    def iter_children(self) -> Iterator[Widget]:
        return iter(())

    @cached_property
    def _subtree_event_mask(self) -> EventMask:
        mask = self.event_mask
        for child in self.iter_children():
            mask |= child._subtree_event_mask
        return mask

    @property
    def hovered(self) -> bool:
        return self._hovered

    def _set_hovered(self, value: bool) -> None:
        if self._hovered != value:
            self._hovered = value
            self.invalidate_paint()

    @property
    def visible(self) -> bool:
        return self._visible

    @visible.setter
    def visible(self, value: bool) -> None:
        if self._visible != value:
            self._visible = value
            self.invalidate_paint()

    @property
    def enabled(self) -> bool:
        return self._enabled

    @enabled.setter
    def enabled(self, value: bool) -> None:
        if self._enabled != value:
            self._enabled = value
            self.invalidate_paint()

    def invalidate_paint(self, rect: Rect | None = None) -> None:
        """Request repaint of a local rectangle, or of the entire widget."""
        parent = getattr(self, 'parent', None)
        if parent is not None:
            if rect is None:
                rect = Rect(0, 0, self.bounds.width, self.bounds.height)
            parent.invalidate_paint(rect.translated(self.bounds.x, self.bounds.y))

    def invalidate_layout(self) -> None:
        self.__dict__.pop('size', None)
        self._invalidate_parent_layout()

    @contextmanager
    def _track_size(self) -> Iterator[None]:
        before = self.size
        yield
        self.__dict__.pop('size', None)
        if self.size != before:
            self._invalidate_parent_layout()

    def _invalidate_parent_layout(self) -> None:
        parent = getattr(self, 'parent', None)
        if parent is not None:
            parent.invalidate_layout()

    def _select_theme(self, theme: Theme) -> Theme:
        return self._theme_override or theme

    def _apply_theme(self, theme: Theme) -> None:
        self.theme = self._select_theme(theme)
        self._resolve_style()
        self.invalidate_layout()
        for child in self.iter_children():
            child._apply_theme(self.theme)

    def _resolve_style(self) -> None:
        pass

    @property
    def size(self) -> Size:
        raise NotImplementedError

    def layout(self, bounds: Rect) -> None:
        self.bounds = bounds

    def draw(self, context: cairo.Context[Any], damage: Rect) -> None:
        """Draw children in order. The caller checks this widget's visibility."""
        for child in self.iter_children():
            if not child.visible:
                continue
            bounds = child.bounds
            child_damage = damage.intersection(bounds)
            if child_damage is None:
                continue
            context.save()
            context.translate(bounds.x, bounds.y)
            context.new_path()
            context.rectangle(0, 0, bounds.width, bounds.height)
            context.clip()
            child.draw(context, child_damage.translated(-bounds.x, -bounds.y))
            context.restore()

    def handle_event(self, event: Event) -> bool:
        return False

    def default_action(self, event: Event) -> None:
        pass

    def _contains_point(self, x: float, y: float) -> bool:
        return (
            self.visible
            and self.enabled
            and 0 <= x < self.bounds.width
            and 0 <= y < self.bounds.height
        )

    def hit_test(self, x: float, y: float, *, mask: EventMask = EventMask.NONE) -> Widget | None:
        """Find the topmost target at a point in this widget's coordinates."""
        if not self._contains_point(x, y):
            return None
        target = self if not mask or self.event_mask & mask else None
        for child in self.iter_children():
            if mask and not child._subtree_event_mask & mask:
                continue
            local_x, local_y = x - child.bounds.x, y - child.bounds.y
            child_target = child.hit_test(local_x, local_y, mask=mask)
            if child_target is not None:
                target = child_target
        return target


class RootWidget(Widget):
    _sui_widget = False

    def __init__(self) -> None:
        super().__init__()
        self.layout_dirty = False
        self.pending_damage: list[Rect] = []

    def invalidate_layout(self) -> None:
        self.layout_dirty = True

    def invalidate_paint(self, rect: Rect | None = None) -> None:
        if rect is not None:
            self.pending_damage.append(rect)


class ContentWidget(Widget):
    """A widget that contains one child."""

    def __init__(
        self,
        content: Widget,
        *,
        style: StyleOverrides | None = None,
        theme: Theme | None = None,
    ) -> None:
        super().__init__(style=style, theme=theme)
        self._content = content
        self._adopt(content)

    def iter_children(self) -> Iterator[Widget]:
        yield self._content

    @property
    def _content_insets(self) -> Padding:
        return Padding()

    @cached_property
    def size(self) -> Size:
        width, height = self._content.size
        insets = self._content_insets
        return (
            math.ceil(width + insets.left + insets.right),
            math.ceil(height + insets.top + insets.bottom),
        )

    def layout(self, bounds: Rect) -> None:
        super().layout(bounds)
        insets = self._content_insets
        self._content.layout(
            Rect(
                insets.left,
                insets.top,
                max(0, bounds.width - insets.left - insets.right),
                max(0, bounds.height - insets.top - insets.bottom),
            )
        )


class _Font:
    def __init__(self, style: FontStyle) -> None:
        self.style = style
        self.size = float(style.size)
        weight = cairo.FONT_WEIGHT_BOLD if style.weight >= 600 else cairo.FONT_WEIGHT_NORMAL
        self.face = cairo.ToyFontFace(style.family, cairo.FONT_SLANT_NORMAL, weight)
        matrix = cairo.Matrix(xx=self.size, yy=self.size)
        self.scaled = cairo.ScaledFont(self.face, matrix, cairo.Matrix(), cairo.FontOptions())

    def text_size(self, text: str) -> tuple[float, float]:
        return self.text_width(text), self.line_height()

    def text_width(self, text: str) -> float:
        extents = self.scaled.text_extents(text)
        return max(extents.width, extents.x_advance)

    def line_height(self) -> float:
        ascent, descent, *_ = self.scaled.extents()
        return ascent + descent

    def baseline(self, height: float) -> float:
        extents = self.scaled.extents()
        return (height - (extents[0] + extents[1])) / 2 + extents[0]

    def apply(self, context: cairo.Context[Any]) -> None:
        context.set_font_face(self.face)
        context.set_font_size(self.size)


class Label(Widget):
    style: LabelStyle[Color]
    _font: _Font

    def __init__(
        self,
        text: str,
        *,
        width: int | None = None,
        height: int | None = None,
        align: str = 'start',
        style: StyleOverrides | None = None,
    ) -> None:
        super().__init__(style=style)
        if (width is not None and width < 0) or (height is not None and height < 0):
            raise ValueError('label dimensions must not be negative')
        self._width = width
        self._height = height
        self._text = text
        self.align = align

    def _resolve_style(self) -> None:
        self.style = merge_style(self.theme.label, self._style_overrides, self.theme)
        self._font = _Font(self.style.font)

    @property
    def text(self) -> str:
        return self._text

    @text.setter
    def text(self, value: str) -> None:
        if value != self._text:
            with self._track_size():
                self._text = value
            self.invalidate_paint()

    @cached_property
    def size(self) -> Size:
        width = self._width
        height = self._height
        if width is None:
            width = math.ceil(self._font.text_width(self._text))
        if height is None:
            height = math.ceil(self._font.line_height())
        return width, height

    def draw(self, context: cairo.Context[Any], damage: Rect) -> None:
        self._font.apply(context)
        context.set_source_rgba(*self.style.fg)
        x = 0.0
        if self.align == 'center':
            x = (self.bounds.width - self._font.text_width(self._text)) / 2
        elif self.align == 'end':
            x = self.bounds.width - self._font.text_width(self._text)
        context.move_to(x, self._font.baseline(self.bounds.height))
        context.show_text(self._text)


class Button(Widget):
    style: ButtonStyle[Color]
    _font: _Font
    event_mask = EventMask.HOVER

    def __init__(
        self,
        text: str,
        *,
        action: Callable[[Button], None] | None = None,
        style: StyleOverrides | None = None,
    ) -> None:
        super().__init__(style=style)
        self._text = text
        self.action = action
        self.pressed = False
        self._keyboard_pressed = False

    def _resolve_style(self) -> None:
        self.style = merge_style(self.theme.button, self._style_overrides, self.theme)
        self._font = _Font(self.style.font)

    @property
    def text(self) -> str:
        return self._text

    @text.setter
    def text(self, value: str) -> None:
        if value != self._text:
            with self._track_size():
                self._text = value
            self.invalidate_paint()

    @cached_property
    def size(self) -> Size:
        width, height = self._font.text_size(self._text)
        return (
            math.ceil(width + self.style.padding.left + self.style.padding.right),
            math.ceil(height + self.style.padding.top + self.style.padding.bottom),
        )

    def _set_pressed(self, value: bool) -> None:
        if self.pressed != value:
            self.pressed = value
            self.invalidate_paint()

    def default_action(self, event: Event) -> None:
        if not self.enabled:
            return
        if isinstance(event, PointerEvent):
            if event.type is EventType.POINTER_DOWN and event.button == 1:
                self._set_pressed(True)
                event.take_focus()
                event.capture_pointer()
                event.handle()
            elif event.type is EventType.POINTER_UP and event.button == 1:
                was_pressed = self.pressed
                self._set_pressed(False)
                event.release_pointer()
                if (
                    was_pressed
                    and self.action is not None
                    and self._contains_point(event.x, event.y)
                ):
                    self.action(self)
                event.handle()
        elif isinstance(event, KeyEvent) and event.key in (13, 32):
            if event.type is EventType.KEY_DOWN and not event.repeat:
                self._keyboard_pressed = True
                self._set_pressed(True)
                event.handle()
            elif event.type is EventType.KEY_UP and self._keyboard_pressed:
                self._keyboard_pressed = False
                self._set_pressed(False)
                if self.action is not None:
                    self.action(self)
                event.handle()
        elif isinstance(event, WindowEvent) and event.type is EventType.FOCUS_LOST:
            self._set_pressed(False)
            self._keyboard_pressed = False
            event.handle()

    def draw(self, context: cairo.Context[Any], damage: Rect) -> None:
        state = self._state_style()
        border_width = float(self.style.border_width)
        inset = border_width / 2
        _rounded_rectangle(
            context,
            inset,
            inset,
            self.bounds.width - border_width,
            self.bounds.height - border_width,
            float(self.style.border_radius),
        )
        context.set_source_rgba(*state.bg)
        if border_width:
            context.fill_preserve()
            context.set_source_rgba(*state.border)
            context.set_line_width(border_width)
            context.stroke()
        else:
            context.fill()

        self._font.apply(context)
        context.set_source_rgba(*state.fg)
        text_width, _ = self._font.text_size(self._text)
        context.move_to(
            (self.bounds.width - text_width) / 2,
            self._font.baseline(self.bounds.height),
        )
        context.show_text(self._text)

    def _state_style(self) -> ButtonStateStyle[Color]:
        if not self.enabled:
            return self.style.disabled
        if self.pressed:
            return self.style.pressed
        if self.hovered:
            return self.style.hovered
        return self.style.normal


def _rounded_rectangle(
    context: cairo.Context[Any],
    x: float,
    y: float,
    width: float,
    height: float,
    radius: float,
) -> None:
    radius = min(radius, width / 2, height / 2)
    context.new_sub_path()
    context.arc(x + width - radius, y + radius, radius, -math.pi / 2, 0)
    context.arc(x + width - radius, y + height - radius, radius, 0, math.pi / 2)
    context.arc(x + radius, y + height - radius, radius, math.pi / 2, math.pi)
    context.arc(x + radius, y + radius, radius, math.pi, math.pi * 3 / 2)
    context.close_path()


__all__ = ['Button', 'ContentWidget', 'Label', 'Widget']
