from __future__ import annotations

import time
from collections import deque

import numpy as np

_BUFFER_SAMPLES = 16384
STALE_SECONDS = 3.0


class TapBuffer:
    """A fixed-size sample history written by ``tap``."""

    def __init__(self, capacity: int = _BUFFER_SAMPLES) -> None:
        self.data = np.empty(capacity, dtype=np.float32)
        self.write_index = 0
        self.count = 0
        self.updated_at = 0.0
        self.samples_written = 0
        self.trigger_level: float | None = None
        self.trigger_sample: int | None = None
        self.trigger_samples: deque[int] = deque(maxlen=capacity)
        self.trigger_periods: deque[int] = deque(maxlen=4)
        self.last_value: float | None = None

    def clear(self) -> None:
        self.write_index = 0
        self.count = 0
        self.samples_written = 0
        self.trigger_level = None
        self.trigger_sample = None
        self.trigger_samples.clear()
        self.trigger_periods.clear()
        self.last_value = None

    def write(self, values: np.ndarray) -> None:
        source = np.asarray(values).reshape(-1)
        capacity = len(self.data)
        size = len(source)
        if size == 0:
            return

        finite = source[np.isfinite(source)]
        if self.trigger_level is None and len(finite):
            minimum = float(np.min(finite))
            maximum = float(np.max(finite))
            if minimum < maximum:
                self.trigger_level = (minimum + maximum) / 2

        if self.trigger_level is not None:
            level = self.trigger_level
            trigger_offsets: list[int] = []
            if self.last_value is not None and self.last_value < level <= source[0]:
                trigger_offsets.append(0)
            crossings = np.flatnonzero((source[:-1] < level) & (source[1:] >= level))
            trigger_offsets.extend(int(index) + 1 for index in crossings)
            for trigger_offset in trigger_offsets:
                trigger_sample = self.samples_written + trigger_offset
                if self.trigger_sample is not None:
                    period = trigger_sample - self.trigger_sample
                    if period > 0:
                        self.trigger_periods.append(period)
                self.trigger_sample = trigger_sample
                self.trigger_samples.append(trigger_sample)
        self.last_value = float(source[-1])

        if size >= capacity:
            self.data[:] = source[-capacity:]
            self.write_index = 0
            self.count = capacity
        else:
            start = self.write_index
            first = min(size, capacity - start)
            self.data[start : start + first] = source[:first]
            remaining = size - first
            if remaining:
                self.data[:remaining] = source[first:]
            self.write_index = (start + size) % capacity
            self.count = min(capacity, self.count + size)
        self.samples_written += size

    def values(self, limit: int) -> np.ndarray:
        count = min(self.count, max(0, limit))
        if count == 0:
            return self.data[:0]

        start = (self.write_index - count) % len(self.data)
        end = start + count
        if end <= len(self.data):
            return self.data[start:end]
        return np.concatenate((self.data[start:], self.data[: end - len(self.data)]))

    def triggered_values(self, count: int) -> tuple[int, np.ndarray] | None:
        if count <= 0:
            return None

        for trigger_sample in reversed(self.trigger_samples):
            samples_after_trigger = self.samples_written - trigger_sample
            if samples_after_trigger < count:
                continue
            if samples_after_trigger > self.count:
                break

            start = (self.write_index - samples_after_trigger) % len(self.data)
            end = start + count
            if end <= len(self.data):
                return trigger_sample, self.data[start:end]
            values = np.concatenate((self.data[start:], self.data[: end - len(self.data)]))
            return trigger_sample, values
        return None

    def frequency(self, sample_rate: float) -> float | None:
        if not self.trigger_periods:
            return None
        average_period = sum(self.trigger_periods) / len(self.trigger_periods)
        return sample_rate / average_period


TAPS: dict[str, TapBuffer] = {}


def tap(name: str, values: np.ndarray) -> np.ndarray:
    """Write an array to a named global scope buffer and return it unchanged."""

    now = time.monotonic()
    buffer = TAPS.get(name)
    if buffer is None:
        buffer = TAPS[name] = TapBuffer()
    elif now - buffer.updated_at > STALE_SECONDS:
        buffer.clear()
    buffer.write(values)
    buffer.updated_at = now
    return values
