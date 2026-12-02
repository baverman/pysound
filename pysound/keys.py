from enum import IntEnum


class Scancode(IntEnum):
    """SDL scancodes used by the virtual piano."""

    A = 4
    B = 5
    C = 6
    D = 7
    E = 8
    G = 10
    H = 11
    I = 12
    J = 13
    L = 15
    M = 16
    N = 17
    O = 18
    P = 19
    Q = 20
    R = 21
    S = 22
    T = 23
    U = 24
    V = 25
    W = 26
    X = 27
    Y = 28
    Z = 29
    NUM_2 = 31
    NUM_3 = 32
    NUM_5 = 34
    NUM_6 = 35
    NUM_7 = 36
    NUM_9 = 38
    NUM_0 = 39
    RETURN = 40
    BACKSPACE = 42
    EQUALS = 46
    LEFT_BRACKET = 47
    RIGHT_BRACKET = 48
    BACKSLASH = 49
    SEMICOLON = 51
    COMMA = 54
    PERIOD = 55
    SLASH = 56
    RIGHT_SHIFT = 229


_LOWER_ROW = (
    Scancode.Z,
    Scancode.S,
    Scancode.X,
    Scancode.D,
    Scancode.C,
    Scancode.V,
    Scancode.G,
    Scancode.B,
    Scancode.H,
    Scancode.N,
    Scancode.J,
    Scancode.M,
    Scancode.COMMA,
    Scancode.L,
    Scancode.PERIOD,
    Scancode.SEMICOLON,
    Scancode.SLASH,
    Scancode.RIGHT_SHIFT,
    Scancode.RETURN,
)
_UPPER_ROW = (
    Scancode.Q,
    Scancode.NUM_2,
    Scancode.W,
    Scancode.NUM_3,
    Scancode.E,
    Scancode.R,
    Scancode.NUM_5,
    Scancode.T,
    Scancode.NUM_6,
    Scancode.Y,
    Scancode.NUM_7,
    Scancode.U,
    Scancode.I,
    Scancode.NUM_9,
    Scancode.O,
    Scancode.NUM_0,
    Scancode.P,
    Scancode.LEFT_BRACKET,
    Scancode.EQUALS,
    Scancode.RIGHT_BRACKET,
    Scancode.BACKSPACE,
    Scancode.BACKSLASH,
)

KEYNOTES = {int(scancode): offset for offset, scancode in enumerate(_LOWER_ROW)}
KEYNOTES.update({int(scancode): offset + 12 for offset, scancode in enumerate(_UPPER_ROW)})


__all__ = ['KEYNOTES', 'Scancode']
