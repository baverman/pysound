from __future__ import annotations

from .backend_sdl3 import SdlApplication
from .layout import Align
from .widgets import Button, Label, Panel
from .widgets.grid import Cell, HStack, VStack


def make_counter_panel() -> Panel:
    label = Label(
        'Total presses: 0',
        style={'content': {'font': {'size': 16}}},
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
        Cell(label, align=Align.CENTER),
        HStack(*buttons, gap=16),
        gap=16,
    )
    return Panel(
        content,
        style={'padding': 24}
    )


def main() -> None:
    application = SdlApplication()
    application.create_window('PySound SUI', make_counter_panel(), (520, 180))
    application.run()


if __name__ == '__main__':
    main()
