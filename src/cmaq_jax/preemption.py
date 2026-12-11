"""Preemption-safe restart helpers for long forward runs on shared GPU clusters.

Kueue (and Slurm with ``--signal``) stop a running workload by sending ``SIGTERM``
and waiting for a grace period before ``SIGKILL``. The helpers here let
``scripts/run_12se1_gpu.py`` defer that signal to the next hour boundary, write a
``float64`` restart checkpoint, and exit; on the next launch, ``--auto-resume``
picks up the newest complete checkpoint in the output directory.

Restart files keep the existing naming convention ``restart_hour_NNNN.npz``,
where ``NNNN`` is the absolute bundle hour index at which the saved state starts
(i.e. the state after running hour ``NNNN - 1``).
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import signal
import sys
from typing import Callable
import zipfile

RESTART_RE = re.compile(r"^restart_hour_(\d{4,})\.npz$")
_REQUIRED_RESTART_MEMBERS = ("conc.npy", "ddep.npy", "xy_first.npy")


def list_restart_checkpoints(out_dir: str | Path) -> list[tuple[int, Path]]:
    """Return ``(hour, path)`` for every ``restart_hour_NNNN.npz`` in ``out_dir``, newest first."""
    d = Path(out_dir)
    if not d.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for p in d.iterdir():
        m = RESTART_RE.match(p.name)
        if m and p.is_file():
            found.append((int(m.group(1)), p))
    found.sort(key=lambda t: t[0], reverse=True)
    return found


def is_complete_restart(path: str | Path, *, check_crc: bool = True) -> bool:
    """Check that ``path`` is a readable ``.npz`` holding the required restart arrays.

    With ``check_crc`` the whole archive is read once to verify member CRCs, which
    catches files truncated by a kill during a (pre-atomic) write.
    """
    try:
        with zipfile.ZipFile(path) as zf:
            names = set(zf.namelist())
            if not all(m in names for m in _REQUIRED_RESTART_MEMBERS):
                return False
            if check_crc and zf.testzip() is not None:
                return False
    except (OSError, zipfile.BadZipFile):
        return False
    return True


def find_resume_point(
    out_dir: str | Path,
    start_hour: int,
    end_hour: int,
    *,
    check_crc: bool = True,
    log: Callable[[str], None] | None = None,
) -> tuple[int, Path] | None:
    """Newest valid restart checkpoint with ``start_hour < hour <= end_hour``.

    Invalid (truncated) candidates are skipped with a log message. Returns
    ``None`` when no usable checkpoint lies inside the requested window, in which
    case the run starts fresh from ``start_hour``.
    """
    for hour, path in list_restart_checkpoints(out_dir):
        if hour <= start_hour or hour > end_hour:
            continue
        if is_complete_restart(path, check_crc=check_crc):
            return hour, path
        if log is not None:
            log(f"Auto-resume: skipping unreadable checkpoint {path}")
    return None


def atomic_save(path: str | Path, writer: Callable[[Path], object]) -> Path:
    """Call ``writer(tmp_path)`` and atomically rename the result onto ``path``.

    The temporary name keeps a ``.npz`` suffix so ``np.savez`` does not append
    another one, and it does not match :data:`RESTART_RE`, so a half-written
    file is never picked up by :func:`find_resume_point`.
    """
    final = Path(path)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_name(f".{final.stem}.partial{final.suffix}")
    try:
        writer(tmp)
        with open(tmp, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, final)
    finally:
        if tmp.exists():
            tmp.unlink()
    return final


class PreemptionGuard:
    """Context manager that turns ``SIGTERM`` (and optionally others) into a flag.

    The main loop polls :attr:`requested` at safe points (hour boundaries), writes
    a checkpoint, and exits. Previous handlers are restored on exit. Signals are
    only intercepted in the main thread (a Python restriction); elsewhere the
    guard is inert.
    """

    def __init__(self, signals: tuple[int, ...] = (signal.SIGTERM,)) -> None:
        self.signals = signals
        self.requested = False
        self.signum: int | None = None
        self._prev: dict[int, object] = {}

    def _handler(self, signum: int, _frame: object) -> None:
        first = not self.requested
        self.requested = True
        self.signum = signum
        if first:
            print(
                f"Received {signal.Signals(signum).name}: will checkpoint at the end of "
                "the current hour and exit.",
                file=sys.stderr,
                flush=True,
            )

    def __enter__(self) -> "PreemptionGuard":
        try:
            for s in self.signals:
                self._prev[s] = signal.signal(s, self._handler)
        except ValueError:
            # Not in the main thread: leave default signal handling in place.
            self._prev.clear()
        return self

    def __exit__(self, *exc: object) -> None:
        for s, h in self._prev.items():
            signal.signal(s, h)  # type: ignore[arg-type]
        self._prev.clear()
