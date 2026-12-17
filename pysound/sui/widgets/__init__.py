from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import cached_property
from typing import Any, ClassVar

import cairo

from ..events import Event, EventMask, EventType, KeyEvent, PointerEvent, WindowEvent
from ..layout import Align, AlignDef, align, resolve_align
from ..styles import BoxStyle, ButtonStyle, LabelStyle, TextStyle
from ..theme import StyleOverrides, Theme
from ..types import Rect, Size

type SizeDef = float | tuple[float | None, float | None] | None


def resolve_size(value: SizeDef, fallback: Size, *, preferred_axis: int = 0) -> Size:
    if value is None:
        return fallback
    if isinstance(value, tuple):
        return (
            fallback[0] if value[0] is None else value[0],
            fallback[1] if value[1] is None else value[1],
        )
    result = list(fallback)
    result[preferred_axis] = value
    return result[0], result[1]


class Widget:
    style_name: ClassVar[str] = 'body'
    preferred_axis = 0
    _sui_widget = True
    parent: Widget
    theme: Theme
    style: BoxStyle
    event_mask = EventMask.NONE

    def __init__(
        self,
        *,
        style: StyleOverrides | None = None,
        minsize: SizeDef = None,
    ) -> None:
        self.bounds = Rect(0.0, 0.0, 0.0, 0.0)
        self._minsize = minsize
        self._visible = True
        self._enabled = True
        self._hovered = False
        self._style_overrides = style if style is not None else {}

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
        if rect is None:
            rect = Rect(0, 0, self.bounds.width, self.bounds.height)
        parent = self.__dict__.get('parent')
        if parent is not None:
            parent.invalidate_paint(rect.translated(self.bounds.x, self.bounds.y))

    def invalidate_layout(self) -> None:
        self.__dict__.pop('size', None)
        parent = self.__dict__.get('parent')
        if parent is not None:
            parent.invalidate_layout()

    def _window_origin(self) -> tuple[RootWidget, float, float]:
        current = self
        x = y = 0.0
        while not isinstance(current, RootWidget):
            x += current.bounds.x
            y += current.bounds.y
            current = current.parent
        return current, x, y

    def _floating_layer(self) -> FloatingLayer:
        root, _, _ = self._window_origin()
        if root.floating is None:
            raise RuntimeError('widget has no window overlay')
        return root.floating

    def show_floating(self, widget: Widget, x: float, y: float) -> None:
        """Show a non-interactive widget at coordinates relative to this widget."""
        layer = self._floating_layer()
        layer._adopt(widget)
        widget.set_theme(self.theme)
        layer.items.append((self, widget, x, y))
        layer.place(self, widget, x, y)

    def move_floating(self, widget: Widget, x: float, y: float) -> None:
        layer = self._floating_layer()
        index = layer.index(self, widget)
        if layer.items[index][2:] != (x, y):
            layer.items[index] = (self, widget, x, y)
            layer.place(self, widget, x, y)

    def hide_floating(self, widget: Widget) -> None:
        layer = self._floating_layer()
        del layer.items[layer.index(self, widget)]
        layer.invalidate_paint(widget.bounds)
        del widget.parent

    @contextmanager
    def _track_size(self) -> Iterator[None]:
        before = self.size
        yield
        self.__dict__.pop('size', None)
        if self.size != before:
            self.invalidate_layout()

    def set_theme(self, theme: Theme) -> None:
        self.theme = theme
        self._resolve_style()
        for child in self.iter_children():
            child.set_theme(theme)

    def _resolve_style(self) -> None:
        self.style = self.theme.resolve(
            self.style_name, BoxStyle, patches={self.style_name: self._style_overrides}
        )

    def content_size(self) -> Size:
        raise NotImplementedError

    @cached_property
    def size(self) -> Size:
        width, height = self.content_size()
        padding = self.style.padding
        width += padding.left + padding.right
        height += padding.top + padding.bottom
        minimum = resolve_size(self._minsize, (0.0, 0.0), preferred_axis=self.preferred_axis)
        return math.ceil(max(width, minimum[0])), math.ceil(max(height, minimum[1]))

    def content_bounds(self) -> Rect:
        padding = self.style.padding
        return Rect(
            padding.left,
            padding.top,
            max(0.0, self.bounds.width - padding.left - padding.right),
            max(0.0, self.bounds.height - padding.top - padding.bottom),
        )

    def layout(self, bounds: Rect) -> None:
        self.bounds = bounds

    def draw(self, context: cairo.Context[Any], damage: Rect) -> None:
        draw_box(context, self.style, Rect(0, 0, self.bounds.width, self.bounds.height))
        self._draw_children(context, damage)

    def _draw_children(self, context: cairo.Context[Any], damage: Rect) -> None:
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
        self.floating: FloatingLayer | None = None

    @property
    def size(self) -> Size:
        return 0.0, 0.0

    def content_size(self) -> Size:
        return 0.0, 0.0

    def draw(self, context: cairo.Context[Any], damage: Rect) -> None:
        pass

    def invalidate_layout(self) -> None:
        self.layout_dirty = True

    def invalidate_paint(self, rect: Rect | None = None) -> None:
        if rect is not None:
            self.pending_damage.append(rect)


class FloatingLayer(RootWidget):
    def __init__(self) -> None:
        super().__init__()
        self.items: list[tuple[Widget, Widget, float, float]] = []

    def iter_children(self) -> Iterator[Widget]:
        for _, widget, _, _ in self.items:
            yield widget

    def index(self, owner: Widget, widget: Widget) -> int:
        for index, (parent, child, _, _) in enumerate(self.items):
            if owner is parent and widget is child:
                return index
        raise ValueError('widget is not floating for this owner')

    def place(self, owner: Widget, widget: Widget, x: float, y: float) -> None:
        _, ox, oy = owner._window_origin()
        old = widget.bounds
        widget.layout(Rect(ox + x, oy + y, *widget.size))
        if old != widget.bounds:
            self.invalidate_paint(old)
        self.invalidate_paint(widget.bounds)

    def layout(self, bounds: Rect) -> None:
        self.bounds = bounds
        self.layout_dirty = False
        for item in self.items:
            self.place(*item)

    def draw(self, context: cairo.Context[Any], damage: Rect) -> None:
        self._draw_children(context, damage)


class Panel(Widget):
    def __init__(
        self,
        content: Widget,
        *,
        align: AlignDef = (Align.CENTER, Align.CENTER),
        style: StyleOverrides | None = None,
        minsize: SizeDef = None,
    ) -> None:
        super().__init__(style=style, minsize=minsize)
        self._content = content
        self.align = resolve_align(align)
        self._adopt(content)

    def iter_children(self) -> Iterator[Widget]:
        yield self._content

    def content_size(self) -> Size:
        return self._content.size

    def layout(self, bounds: Rect) -> None:
        super().layout(bounds)
        self._content.layout(align(self.content_bounds(), self._content.size, self.align))


class Label(Widget):
    style_name = 'label'
    style: LabelStyle

    def __init__(
        self,
        text: str,
        *,
        size: SizeDef = None,
        align: AlignDef = (Align.START, Align.CENTER),
        style: StyleOverrides | None = None,
        minsize: SizeDef = None,
    ) -> None:
        super().__init__(style=style, minsize=minsize)
        self._size = size
        self._text = text
        self.align = resolve_align(align)

    def _resolve_style(self) -> None:
        self.style = self.theme.resolve(
            self.style_name, LabelStyle, patches={self.style_name: self._style_overrides}
        )

    @property
    def text(self) -> str:
        return self._text

    @text.setter
    def text(self, value: str) -> None:
        if value != self._text:
            with self._track_size():
                self._text = value
            self.invalidate_paint()

    def content_size(self) -> Size:
        return resolve_size(self._size, self.style.content.font.text_size(self._text))

    def draw(self, context: cairo.Context[Any], damage: Rect) -> None:
        super().draw(context, damage)
        _draw_text(context, self._text, self.style.content, self.content_bounds(), self.align)


class Button(Widget):
    style_name = 'button'
    style: ButtonStyle
    hovered_style: ButtonStyle
    pressed_style: ButtonStyle
    disabled_style: ButtonStyle
    event_mask = EventMask.HOVER

    def __init__(
        self,
        text: str,
        *,
        action: Callable[[Button], None] | None = None,
        align: AlignDef = (Align.CENTER, Align.CENTER),
        style: StyleOverrides | None = None,
        minsize: SizeDef = None,
    ) -> None:
        super().__init__(style=style, minsize=minsize)
        self._text = text
        self.align = resolve_align(align)
        self.action = action
        self.pressed = False
        self._keyboard_pressed = False

    def _resolve_style(self) -> None:
        name = self.style_name
        patches = {name: self._style_overrides}
        self.style = self.theme.resolve(name, ButtonStyle, patches=patches)
        self.hovered_style = self.theme.resolve(f'{name}:hovered', ButtonStyle, patches=patches)
        self.pressed_style = self.theme.resolve(f'{name}:pressed', ButtonStyle, patches=patches)
        self.disabled_style = self.theme.resolve(f'{name}:disabled', ButtonStyle, patches=patches)

    @property
    def text(self) -> str:
        return self._text

    @text.setter
    def text(self, value: str) -> None:
        if value != self._text:
            with self._track_size():
                self._text = value
            self.invalidate_paint()

    def content_size(self) -> Size:
        return self.style.content.font.text_size(self._text)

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
        draw_box(context, state, Rect(0, 0, self.bounds.width, self.bounds.height))
        _draw_text(context, self._text, state.content, self.content_bounds(), self.align)

    def _state_style(self) -> ButtonStyle:
        if not self.enabled:
            return self.disabled_style
        if self.pressed:
            return self.pressed_style
        if self.hovered:
            return self.hovered_style
        return self.style


def draw_box(context: cairo.Context[Any], style: BoxStyle, bounds: Rect) -> None:
    if bounds.width <= 0 or bounds.height <= 0:
        return
    border = style.border
    stroke = max(0.0, border.width)
    inset = stroke / 2
    _rounded_rectangle(
        context,
        bounds.x + inset,
        bounds.y + inset,
        max(0.0, bounds.width - stroke),
        max(0.0, bounds.height - stroke),
        border.radius,
    )
    context.set_source_rgba(*style.bg)
    if stroke:
        context.fill_preserve()
        context.set_source_rgba(*border.color)
        context.set_line_width(stroke)
        context.stroke()
    else:
        context.fill()


def _draw_text(
    context: cairo.Context[Any],
    text: str,
    style: TextStyle,
    bounds: Rect,
    alignment: tuple[Align, Align],
) -> None:
    font = style.font
    text_bounds = align(bounds, font.text_size(text), alignment)
    font.apply(context)
    context.set_source_rgba(*style.color)
    context.move_to(text_bounds.x, text_bounds.y + font.baseline(text_bounds.height))
    context.show_text(text)


def _rounded_rectangle(
    context: cairo.Context[Any],
    x: float,
    y: float,
    width: float,
    height: float,
    radius: float,
) -> None:
    radius = max(0.0, min(radius, width / 2, height / 2))
    context.new_sub_path()
    context.arc(x + width - radius, y + radius, radius, -math.pi / 2, 0)
    context.arc(x + width - radius, y + height - radius, radius, 0, math.pi / 2)
    context.arc(x + radius, y + height - radius, radius, math.pi / 2, math.pi)
    context.arc(x + radius, y + radius, radius, math.pi, math.pi * 3 / 2)
    context.close_path()


__all__ = [
    'Button',
    'Label',
    'Panel',
    'RootWidget',
    'SizeDef',
    'Widget',
    'draw_box',
    'resolve_size',
]
