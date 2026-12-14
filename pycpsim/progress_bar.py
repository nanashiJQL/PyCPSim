"""A throttled, single-line terminal display for simulation callbacks."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TextIO


class ProgressBar:
    def __init__(
        self,
        stream: TextIO,
        *,
        enabled: bool = True,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.enabled = enabled and stream.isatty()
        self._stream = stream
        self._clock = time.monotonic if clock is None else clock
        self._started_at = self._clock()
        self._last_refresh: float | None = None
        self._width = 0
        self._closed = False

    def __call__(self, info: dict[str, object]) -> None:
        if not self.enabled or self._closed:
            return
        now = self._clock()
        fraction = max(0.0, min(1.0, float(info["progress"])))
        # Throttled to five refreshes a second; the last update always shows.
        if self._last_refresh is not None and now - self._last_refresh < 0.2 and fraction < 1.0:
            return

        current_time = float(info["time_s"])
        step = int(info["step"])
        total_steps = int(info["total_steps"])
        # The callback has no t_stop. Infer the effective end of the time
        # grid once a nonzero step arrives; at step zero it is still unknown.
        stop = f"{current_time * total_steps / step:.2f}" if step else ("0.00" if not total_steps else "?")
        elapsed = max(0.0, now - self._started_at)
        eta = f"{elapsed * (1.0 - fraction) / fraction:.0f} s" if fraction else "?"
        filled = int(fraction * 10)
        line = (
            f"[{'#' * filled}{'-' * (10 - filled)}] {int(fraction * 100):3d}%"
            f"  t = {current_time:.2f} / {stop} s"
            f"  elapsed {elapsed:.0f} s  ETA {eta}"
        )
        self._stream.write("\r" + line.ljust(self._width))
        self._stream.flush()
        self._width = max(self._width, len(line))
        self._last_refresh = now

    def close(self) -> None:
        """End a displayed line, including when the simulation raised."""
        if self._width and not self._closed:
            self._stream.write("\n")
            self._stream.flush()
        self._closed = True
