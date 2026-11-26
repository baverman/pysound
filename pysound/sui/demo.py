from __future__ import annotations

from .backend_sdl2 import SdlApplication
from .layout import Align, Dynamic
from .widgets import Button, Label
from .widgets.grid import Cell, Grid, HStack, VStack


def make_counter_panel() -> Grid:
    label = Label(
        'Total presses: 0', width=200, align='center', style={'content': {'font': {'size': 16}}}
    )
    presses: dict[Button, int] = {}

    def count_press(button: Button) -> None:
        presses[button] = presses.get(button, 0) + 1
        button.text = f'{buttons[button]}: {presses[button]}'
        label.text = f'Total presses: {sum(presses.values())}'

    buttons = {
        Button(f'{name}: 0', action=count_press): name for name in ('First', 'Second', 'Third')
    }
    content = VStack(
        Cell(label, horizontal=Align.CENTER),
        HStack(*buttons, gap=16),
        gap=16,
    )
    return Grid(
        Cell(content, horizontal=Align.CENTER, vertical=Align.CENTER),
        columns=[Dynamic()],
        rows=[Dynamic()],
        padding=24,
    )


def main() -> None:
    application = SdlApplication()
    window = application.create_window('PySound SUI', (520, 180))
    window.set_root(make_counter_panel())
    application.run()


if __name__ == '__main__':
    main()
