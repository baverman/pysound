from __future__ import annotations

from collections.abc import Callable

from . import Application, Window
from .layout import Align
from .widgets import Button, Label, Panel
from .widgets.grid import Cell, HStack, VStack

SIDES = ('Top', 'Bottom', 'Left', 'Right')


class Demo:
    def __init__(self, application: Application) -> None:
        self.application = application
        self.window: Window | None = None
        self.child: Window | None = None
        self.child_label: Label | None = None

    def grow(self, _: Button) -> None:
        window = self.window
        if window is not None:
            width, height = window.size
            window.resize((width + 60, height + 40))

    def shrink(self, _: Button) -> None:
        window = self.window
        if window is not None:
            width, height = window.size
            window.resize((width - 60, height - 40))

    def place(self, side: str) -> None:
        window = self.window
        if window is None:
            return
        if self.child is None or self.child.closed:
            label = Label(side, align=(Align.CENTER, Align.CENTER))
            content = Panel(
                label,
                align=(Align.CENTER, Align.CENTER),
                style={'padding': 16},
            )
            self.child = self.application.create_window(
                f'{side} window', content, (240, 120), owner=window
            )
            self.child_label = label
        elif self.child_label is not None:
            self.child_label.text = side

        main_frame = window.frame
        child_frame = self.child.frame
        x = main_frame.x + main_frame.width / 2 - child_frame.width / 2
        y = main_frame.y + main_frame.height / 2 - child_frame.height / 2
        frames = {
            'top': (x, main_frame.y - child_frame.height),
            'bottom': (x, main_frame.y + main_frame.height),
            'left': (main_frame.x - child_frame.width, y),
            'right': (main_frame.x + main_frame.width, y),
        }
        position = frames[side.lower()]
        self.child.move_frame((round(position[0]), round(position[1])))


def place_action(demo: Demo, side: str) -> Callable[[Button], None]:
    def action(_: Button) -> None:
        demo.place(side)

    return action


def make_panel(demo: Demo) -> Panel:
    size_buttons = HStack(
        Button('Bigger', action=demo.grow),
        Button('Smaller', action=demo.shrink),
        gap=12,
    )
    side_buttons = HStack(
        *(Button(side, action=place_action(demo, side)) for side in SIDES),
        gap=12,
    )
    content = VStack(
        Cell(Label('Window geometry'), align=Align.CENTER),
        Cell(size_buttons, align=Align.CENTER),
        Cell(side_buttons, align=Align.CENTER),
        gap=16,
    )
    return Panel(
        content,
        align=(Align.CENTER, Align.CENTER),
        style={'padding': 24},
    )


def main() -> None:
    application = Application()
    demo = Demo(application)
    demo.window = application.create_window('Window geometry', make_panel(demo))
    application.run()


if __name__ == '__main__':
    main()
