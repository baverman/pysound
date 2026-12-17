from __future__ import annotations

import math

from . import Application
from .layout import Align
from .widgets import Button, Label, Panel
from .widgets.frame import Frame
from .widgets.grid import Cell, HStack, VStack
from .widgets.knob import Knob
from .widgets.segmented import SegmentedSelector
from .widgets.slider import Slider
from .widgets.text_entry import TextEntry
from .widgets.waveform import Waveform


def make_widget_panel() -> Panel:
    def status_text() -> str:
        return (
            f'Level: {level.value:.2f}   Offset: {offset.value:+.2f}   Cycles: {cycles.value:.0f}'
        )

    def preview_samples() -> list[float]:
        samples = []
        for index in range(400):
            phase = index / 400 * cycles.value
            sine = math.sin(math.tau * phase)
            match shape.selected:
                case 1:
                    sample = 2 * math.asin(sine) / math.pi
                case 2:
                    sample = 1.0 if sine >= 0 else -1.0
                case _:
                    sample = sine
            samples.append(level.value * sample + offset.value)
        return samples

    def refresh(_: Slider | Knob | SegmentedSelector | None = None) -> None:
        status.text = status_text()
        waveform.set_samples(preview_samples())

    level = Slider(size=(160, 24), value=0.6, action=refresh, value_label='{:.2f}'.format)
    offset = Slider(
        size=(24, 120),
        from_=-0.4,
        to=0.4,
        orientation='vertical',
        action=refresh,
        value_label='{:+.2f}'.format,
    )
    cycles = Knob(from_=1, to=8, value=3, step=1, action=refresh)
    shape = SegmentedSelector(
        ('Sine', 'Triangle', 'Square'), orientation='vertical', action=refresh
    )
    waveform = Waveform(preview_samples(), size=(400, 100))
    status = Label(status_text(), size=400)
    text_entry = TextEntry('Edit me')

    def reset(_: Button) -> None:
        level.value, offset.value, cycles.value, shape.selected = 0.6, 0, 3, 0
        refresh()

    controls = HStack(
        VStack(Label('Level'), level, gap=8),
        VStack(Label('Offset'), offset, gap=8),
        VStack(Label('Cycles'), cycles, gap=8),
        VStack(Label('Shape'), shape, gap=8),
        gap=16,
    )
    content = Frame(
        VStack(
            controls,
            VStack(Label('Text entry'), text_entry, gap=4),
            waveform,
            status,
            Cell(Button('Reset', action=reset), align=Align.START),
            gap=12,
        ),
        label='SUI widgets',
    )
    return Panel(content, style={'padding': 8})


def main() -> None:
    application = Application()
    application.create_window('SUI widget demo', make_widget_panel())
    application.run()


if __name__ == '__main__':
    main()
