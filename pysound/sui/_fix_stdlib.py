from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:

    def cache[**P, R](fn: Callable[P, R]) -> Callable[P, R]:
        return fn

else:
    from functools import cache

__all__ = ['cache']
