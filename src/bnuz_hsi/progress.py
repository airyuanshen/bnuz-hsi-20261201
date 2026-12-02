"""Lightweight, low-overhead tqdm progress bar wrapper with graceful fallback."""
import sys
from typing import Iterable, Optional

try:
    from tqdm.auto import tqdm as _tqdm
except ImportError:
    _tqdm = None


class _FallbackBar:
    """Minimal no-dependency stand-in if tqdm is unavailable."""

    def __init__(self, iterable=None, total: Optional[int] = None, desc: str = "", unit: str = "it", **_kw):
        self._iter = iterable
        self.total = total
        self.desc = desc
        self.unit = unit
        self.n = 0

    def __iter__(self):
        if self._iter is None:
            return iter(())
        for item in self._iter:
            yield item
            self.n += 1

    def update(self, n: float = 1):
        self.n += n

    def set_postfix(self, ordered_dict=None, refresh=True, **kwargs):
        pass

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def pbar(
    iterable: Optional[Iterable] = None,
    *,
    total: Optional[float] = None,
    desc: str = "",
    unit: str = "it",
    unit_scale: bool = False,
    leave: bool = True,
    disable: bool = False,
):
    """Create a sleek, non-spammy progress bar (0.25s min refresh to avoid loop overhead)."""
    if _tqdm is None or disable:
        return _FallbackBar(iterable, total=total, desc=desc, unit=unit)
    return _tqdm(
        iterable,
        total=total,
        desc=desc,
        unit=unit,
        unit_scale=unit_scale,
        leave=leave,
        dynamic_ncols=True,
        mininterval=0.25,
        file=sys.stdout,
        bar_format="{desc}: {percentage:3.0f}%|{bar:24}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]",
    )
