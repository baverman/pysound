from __future__ import annotations

import time
import tkinter as tk
from typing import Any

import customtkinter as ctk  # type: ignore[import-untyped]
import numpy as np

from .. import core

from ..scope import STALE_SECONDS, TAPS

_REFRESH_MS = 33
_TEXT_UPDATE_FRAMES = round(1000 / _REFRESH_MS)


class Scope:
    """Window that draws active global signal taps."""

    def __init__(self, parent: Any, *, title: str = 'Signal scope') -> None:
        self.window = ctk.CTkToplevel(parent)
        self.window.title(title)
        parent.update_idletasks()
        x = parent.winfo_rootx()
        y = parent.winfo_rooty() + parent.winfo_height()
        self.window.geometry(f'600x200+{x}+{y}')
        self.window.protocol('WM_DELETE_WINDOW', self.close)

        background = _theme_color(ctk.ThemeManager.theme['CTkFrame']['fg_color'])
        self.canvas = tk.Canvas(self.window, background=background, highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.hold_button = ctk.CTkButton(
            self.window,
            text='Hold',
            width=56,
            height=24,
            command=self._toggle_hold,
        )
        self.hold_button.place(relx=0.5, y=4, anchor='n')
        self._closed = False
        self._frame = 0
        self._text: dict[str, tuple[str, str, str]] = {}
        self._captures: dict[str, tuple[int, int, np.ndarray]] = {}
        self._display: dict[str, np.ndarray] = {}
        self._hold = False
        self._draw()

    def close(self) -> None:
        self._closed = True
        self.window.destroy()

    def _toggle_hold(self) -> None:
        self._hold = not self._hold
        self.hold_button.configure(text='Run' if self._hold else 'Hold')

    def _draw(self) -> None:
        if self._closed:
            return

        canvas = self.canvas
        canvas.delete('all')
        width = max(1, canvas.winfo_width())
        height = max(1, canvas.winfo_height())
        self._frame += 1
        update_text = self._frame % _TEXT_UPDATE_FRAMES == 0
        now = time.monotonic()
        active = [
            (name, buffer)
            for name, buffer in list(TAPS.items())
            if buffer.count and now - buffer.updated_at <= STALE_SECONDS
        ]

        text_color = _theme_color(ctk.ThemeManager.theme['CTkLabel']['text_color'])
        signal_color = _theme_color(ctk.ThemeManager.theme['CTkProgressBar']['progress_color'])
        grid_color = _theme_color(ctk.ThemeManager.theme['CTkProgressBar']['fg_color'])

        if not active:
            canvas.create_text(
                width / 2,
                height / 2,
                text='No active taps',
                fill=text_color,
            )
            canvas.after(_REFRESH_MS, self._draw)
            return

        band_height = height / len(active)
        for index, (name, buffer) in enumerate(active):
            top = index * band_height
            bottom = (index + 1) * band_height
            triggered = buffer.triggered_values(width)
            if triggered is not None:
                trigger_sample, triggered_values = triggered
                cached = self._captures.get(name)
                if cached is None or cached[:2] != (trigger_sample, width):
                    self._captures[name] = (trigger_sample, width, triggered_values.copy())
            cached = self._captures.get(name)
            candidate = (
                cached[2] if cached is not None and cached[1] == width else buffer.values(width)
            )
            if not self._hold or name not in self._display:
                self._display[name] = candidate.copy()
            values = self._display[name]
            self._draw_signal(
                name,
                values,
                top,
                bottom,
                width,
                text_color,
                signal_color,
                grid_color,
                buffer.frequency(core.FREQ),
                update_text and not self._hold,
            )

        canvas.after(_REFRESH_MS, self._draw)

    def _draw_signal(
        self,
        name: str,
        values: np.ndarray,
        top: float,
        bottom: float,
        width: int,
        text_color: str,
        signal_color: str,
        grid_color: str,
        frequency: float | None,
        update_text: bool,
    ) -> None:
        if len(values) == 0:
            return
        frequency_text = 'freq=--' if frequency is None else f'freq={frequency:.6g}Hz'

        finite = np.isfinite(values)
        if not np.any(finite):
            if update_text or name not in self._text:
                self._text[name] = ('min=nan', 'max=nan', frequency_text)
            self._draw_labels(name, top, bottom, width, text_color)
            self.canvas.create_line(0, bottom - 1, width, bottom - 1, fill=grid_color)
            return

        finite_values = values[finite]
        minimum = float(np.min(finite_values))
        maximum = float(np.max(finite_values))
        if update_text or name not in self._text:
            self._text[name] = (
                f'min={minimum:.6g}',
                f'max={maximum:.6g}',
                frequency_text,
            )
        plot_top = top
        plot_bottom = bottom

        if minimum == maximum:
            mapped = np.full(len(values), (plot_top + plot_bottom) / 2)
        else:
            safe_values = np.where(finite, values, minimum)
            mapped = plot_bottom - (safe_values - minimum) * (
                (plot_bottom - plot_top) / (maximum - minimum)
            )

        if minimum < 0 < maximum:
            zero_y = plot_bottom - (0 - minimum) * (
                (plot_bottom - plot_top) / (maximum - minimum)
            )
            self.canvas.create_line(0, zero_y, width, zero_y, fill=grid_color)

        x_start = width - len(values)
        if len(values) == 1:
            y = float(mapped[0])
            self.canvas.create_oval(
                x_start - 1,
                y - 1,
                x_start + 1,
                y + 1,
                fill=signal_color,
                outline=signal_color,
            )
        else:
            x = np.arange(x_start, width, dtype=np.float32)
            points = np.column_stack((x, mapped)).reshape(-1).tolist()
            self.canvas.create_line(*points, fill=signal_color)

        self._draw_labels(name, top, bottom, width, text_color)
        self.canvas.create_line(0, bottom - 1, width, bottom - 1, fill=grid_color)

    def _draw_labels(
        self,
        name: str,
        top: float,
        bottom: float,
        width: int,
        color: str,
    ) -> None:
        minimum, maximum, frequency = self._text[name]
        self.canvas.create_text(6, top + 6, anchor='nw', text=name, fill=color)
        self.canvas.create_text(width - 6, top + 6, anchor='ne', text=maximum, fill=color)
        self.canvas.create_text(width - 6, bottom - 6, anchor='se', text=minimum, fill=color)
        self.canvas.create_text(6, bottom - 6, anchor='sw', text=frequency, fill=color)


def _theme_color(color: Any) -> str:
    if isinstance(color, (tuple, list)):
        return str(color[0 if ctk.get_appearance_mode() == 'Light' else 1])
    return str(color)
