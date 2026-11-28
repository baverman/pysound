from __future__ import annotations

from .backend_sdl3 import SdlApplication, SdlWindow
from .layout import Align, Dynamic
from .widgets import Button, Label
from .widgets.grid import Cell, Grid, HStack, VStack

SIDES = ('Top', 'Bottom', 'Left', 'Right')


class Demo:
    def __init__(self, application: SdlApplication) -> None:
        self.application = application
        self.window: SdlWindow | None = None
        self.child: SdlWindow | None = None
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
            label = Label(side, align='center')
            content = Grid(
                Cell(label, horizontal=Align.CENTER, vertical=Align.CENTER),
                columns=[Dynamic()],
                rows=[Dynamic()],
                padding=16,
            )
            self.child = self.application.create_window(
                f'{side} window', (240, 120), content, owner=window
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
        self.child.move_frame(tuple(round(value) for value in frames[side.lower()]))


def make_panel(demo: Demo) -> Grid:
    size_buttons = HStack(
        Button('Bigger', action=demo.grow),
        Button('Smaller', action=demo.shrink),
        gap=12,
    )
    side_buttons = HStack(
        *(Button(side, action=lambda _, side=side: demo.place(side)) for side in SIDES),
        gap=12,
    )
    content = VStack(
        Cell(Label('Window geometry'), horizontal=Align.CENTER),
        Cell(size_buttons, horizontal=Align.CENTER),
        Cell(side_buttons, horizontal=Align.CENTER),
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
    demo = Demo(application)
    demo.window = application.create_window('Window geometry', (560, 220), make_panel(demo))
    application.run()


if __name__ == '__main__':
    main()
