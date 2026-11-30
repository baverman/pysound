from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import cairo

from ..events import (
    Event,
    EventMask,
    EventType,
    Key,
    KeyEvent,
    Modifier,
    PointerEvent,
    TextInputEvent,
    WindowEvent,
)
from ..styles import TextEntryStyle
from ..theme import StyleOverrides
from ..types import Rect, Size
from . import SizeDef, Widget, draw_box, resolve_size


class TextEntry(Widget):
    style_name = 'entry'
    event_mask = EventMask.POINTER_MOVE
    accepts_text_input = True
    style: TextEntryStyle
    focused_style: TextEntryStyle

    def __init__(
        self,
        text: str = '',
        *,
        size: SizeDef = None,
        action: Callable[[TextEntry], None] | None = None,
        style: StyleOverrides | None = None,
        minsize: SizeDef = None,
    ) -> None:
        super().__init__(style=style, minsize=minsize)
        self._text = self._single_line(text)
        self._size = size
        self.action = action
        self.caret = len(self._text)
        self.anchor = self.caret
        self.scroll_x = 0.0
        self._focused = False
        self._dragging = False

    def _resolve_style(self) -> None:
        name = self.style_name
        patches = {name: self._style_overrides}
        self.style = self.theme.resolve(name, TextEntryStyle, patches=patches)
        self.focused_style = self.theme.resolve(f'{name}:focused', TextEntryStyle, patches=patches)

    def content_size(self) -> Size:
        return resolve_size(self._size, (self.style.width, self.style.content.font.line_height()))

    @property
    def text(self) -> str:
        return self._text

    @text.setter
    def text(self, value: str) -> None:
        value = self._single_line(value)
        if value == self._text:
            return
        self._text = value
        self.caret = min(self.caret, len(value))
        self.anchor = self.caret
        self._ensure_caret_visible()
        self.invalidate_paint()

    @property
    def selection(self) -> tuple[int, int]:
        return min(self.anchor, self.caret), max(self.anchor, self.caret)

    def layout(self, bounds: Rect) -> None:
        super().layout(bounds)
        self._ensure_caret_visible()

    def default_action(self, event: Event) -> None:
        if not self.enabled:
            return
        if isinstance(event, PointerEvent):
            self._pointer_action(event)
        elif isinstance(event, TextInputEvent) and event.type is EventType.TEXT_INPUT:
            self._replace_selection(event.text)
            event.handle()
        elif isinstance(event, KeyEvent) and event.type is EventType.KEY_DOWN:
            if self._key_action(event):
                event.handle()
        elif isinstance(event, WindowEvent):
            if event.type is EventType.FOCUS_GAINED:
                self._focused = True
                self.invalidate_paint()
            elif event.type is EventType.FOCUS_LOST:
                self._focused = False
                self._dragging = False
                self.invalidate_paint()

    def _pointer_action(self, event: PointerEvent) -> None:
        if event.button == 1 and event.type is EventType.POINTER_DOWN:
            event.take_focus()
            self.caret = self._position_at(event.x)
            self.anchor = self.caret
            self._dragging = True
            event.capture_pointer()
            self._ensure_caret_visible()
            self.invalidate_paint()
            event.handle()
        elif event.type is EventType.POINTER_MOVE and self._dragging:
            self.caret = self._position_at(event.x)
            self._ensure_caret_visible()
            self.invalidate_paint()
            event.handle()
        elif event.button == 1 and event.type is EventType.POINTER_UP and self._dragging:
            self._dragging = False
            event.release_pointer()
            event.handle()

    def _key_action(self, event: KeyEvent) -> bool:
        modifiers = Modifier(event.modifiers)
        command = Modifier.GUI if sys.platform == 'darwin' else Modifier.CTRL
        if modifiers & command:
            key = event.key
            if key == ord('a'):
                self.anchor = 0
                self.caret = len(self._text)
                self.invalidate_paint()
                return True
            if key == ord('c'):
                self._copy(event)
                return True
            if key == ord('x'):
                self._copy(event)
                if self.anchor != self.caret:
                    self._replace_selection('')
                return True
            if key == ord('v'):
                self._replace_selection(event.dispatcher.get_clipboard_text())
                return True
            return False

        extend = bool(modifiers & Modifier.SHIFT)
        if event.key == Key.LEFT:
            self._move_caret(max(0, self.caret - 1), extend)
        elif event.key == Key.RIGHT:
            self._move_caret(min(len(self._text), self.caret + 1), extend)
        elif event.key == Key.HOME:
            self._move_caret(0, extend)
        elif event.key == Key.END:
            self._move_caret(len(self._text), extend)
        elif event.key == Key.BACKSPACE:
            if self.anchor != self.caret:
                self._replace_selection('')
            elif self.caret:
                self.anchor = self.caret - 1
                self._replace_selection('')
        elif event.key == Key.DELETE:
            if self.anchor != self.caret:
                self._replace_selection('')
            elif self.caret < len(self._text):
                self.anchor = self.caret + 1
                self._replace_selection('')
        elif event.key == Key.RETURN:
            return True
        elif event.key == Key.ESCAPE:
            self.anchor = self.caret
            self.invalidate_paint()
        else:
            return False
        return True

    def _move_caret(self, position: int, extend: bool) -> None:
        if not extend:
            self.anchor = position
        self.caret = position
        self._ensure_caret_visible()
        self.invalidate_paint()

    def _copy(self, event: KeyEvent) -> None:
        start, end = self.selection
        if start != end:
            event.dispatcher.set_clipboard_text(self._text[start:end])

    def _replace_selection(self, value: str) -> None:
        value = self._single_line(value)
        start, end = self.selection
        text = self._text[:start] + value + self._text[end:]
        changed = text != self._text
        self._text = text
        self.caret = start + len(value)
        self.anchor = self.caret
        self._ensure_caret_visible()
        self.invalidate_paint()
        if changed and self.action is not None:
            self.action(self)

    def _position_at(self, x: float) -> int:
        font = self.style.content.font
        target = x - self.style.padding.left + self.scroll_x
        if target <= 0:
            return 0
        previous = 0.0
        for position in range(1, len(self._text) + 1):
            current = font.text_advance(self._text[:position])
            if target < (previous + current) / 2:
                return position - 1
            previous = current
        return len(self._text)

    def _ensure_caret_visible(self) -> None:
        if 'style' not in self.__dict__:
            return
        content = self.content_bounds()
        width = max(0.0, content.width)
        caret_x = self.style.content.font.text_advance(self._text[: self.caret])
        if caret_x < self.scroll_x:
            self.scroll_x = caret_x
        elif caret_x > self.scroll_x + width:
            self.scroll_x = caret_x - width
        text_advance = self.style.content.font.text_advance(self._text)
        self.scroll_x = max(0.0, min(self.scroll_x, max(0.0, text_advance - width)))

    def draw(self, context: cairo.Context[Any], damage: Rect) -> None:
        style = self.focused_style if self._focused else self.style
        draw_box(context, style, Rect(0, 0, self.bounds.width, self.bounds.height))
        content = self.content_bounds()
        font = style.content.font
        origin_x = content.x - self.scroll_x

        context.save()
        context.rectangle(content.x, content.y, content.width, content.height)
        context.clip()

        start, end = self.selection
        if start != end:
            selection_start = font.text_advance(self._text[:start])
            selection_end = font.text_advance(self._text[:end])
            selection_x = origin_x + selection_start
            selection_width = selection_end - selection_start
            context.set_source_rgba(*style.selection)
            context.rectangle(selection_x, content.y, selection_width, content.height)
            context.fill()

        font.apply(context)
        context.set_source_rgba(*style.content.color)
        context.move_to(origin_x, content.y + font.baseline(content.height))
        context.show_text(self._text)

        if self._focused:
            caret_x = origin_x + font.text_advance(self._text[: self.caret])
            context.set_source_rgba(*style.caret)
            context.set_line_width(1)
            context.move_to(caret_x + 0.5, content.y + 1)
            context.line_to(caret_x + 0.5, content.y + content.height - 1)
            context.stroke()

        context.restore()

    @staticmethod
    def _single_line(value: str) -> str:
        return value.replace('\r\n', ' ').replace('\r', ' ').replace('\n', ' ')
