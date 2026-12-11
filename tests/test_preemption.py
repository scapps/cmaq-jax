"""Unit tests for preemption-safe restart helpers (``cmaq_jax.preemption``)."""

from __future__ import annotations

import os
from pathlib import Path
import signal

import numpy as np
import pytest

from cmaq_jax.preemption import (
    PreemptionGuard,
    atomic_save,
    find_resume_point,
    is_complete_restart,
    list_restart_checkpoints,
)


def _write_restart(path: Path) -> None:
    np.savez(
        path,
        conc=np.ones((2, 2, 2, 3)),
        ddep=np.zeros((2, 2, 3)),
        xy_first=np.array([True, False]),
    )


def test_list_restart_checkpoints_sorted_and_filtered(tmp_path: Path) -> None:
    for h in (24, 15, 48):
        _write_restart(tmp_path / f"restart_hour_{h:04d}.npz")
    (tmp_path / "restart_hour_0012.npz.bak").write_text("x")
    (tmp_path / ".restart_hour_0060.partial.npz").write_text("x")
    (tmp_path / "aconc_aelmo_hour_0001.npz").write_text("x")
    hours = [h for h, _ in list_restart_checkpoints(tmp_path)]
    assert hours == [48, 24, 15]
    assert list_restart_checkpoints(tmp_path / "missing") == []


def test_find_resume_point_window(tmp_path: Path) -> None:
    for h in (15, 24, 48):
        _write_restart(tmp_path / f"restart_hour_{h:04d}.npz")
    assert find_resume_point(tmp_path, 0, 48)[0] == 48
    assert find_resume_point(tmp_path, 0, 30)[0] == 24
    # A checkpoint at exactly start_hour is the run's own input, not progress.
    assert find_resume_point(tmp_path, 24, 40) is None
    assert find_resume_point(tmp_path, 15, 40)[0] == 24


def test_find_resume_point_skips_truncated(tmp_path: Path) -> None:
    _write_restart(tmp_path / "restart_hour_0024.npz")
    good = (tmp_path / "restart_hour_0024.npz").read_bytes()
    (tmp_path / "restart_hour_0036.npz").write_bytes(good[: len(good) // 2])
    msgs: list[str] = []
    found = find_resume_point(tmp_path, 0, 48, log=msgs.append)
    assert found is not None and found[0] == 24
    assert any("restart_hour_0036" in m for m in msgs)
    assert not is_complete_restart(tmp_path / "restart_hour_0036.npz")


def test_is_complete_restart_requires_state_arrays(tmp_path: Path) -> None:
    p = tmp_path / "restart_hour_0001.npz"
    np.savez(p, conc=np.ones(3))
    assert not is_complete_restart(p)


def test_atomic_save_success_and_failure(tmp_path: Path) -> None:
    final = tmp_path / "restart_hour_0005.npz"
    atomic_save(final, _write_restart)
    assert is_complete_restart(final)
    assert sorted(p.name for p in tmp_path.iterdir()) == [final.name]

    def _boom(tmp: Path) -> None:
        tmp.write_bytes(b"partial")
        raise RuntimeError("killed mid-write")

    with pytest.raises(RuntimeError):
        atomic_save(tmp_path / "restart_hour_0006.npz", _boom)
    assert sorted(p.name for p in tmp_path.iterdir()) == [final.name]


def test_preemption_guard_flags_sigterm_and_restores_handler() -> None:
    before = signal.getsignal(signal.SIGTERM)
    with PreemptionGuard() as guard:
        assert not guard.requested
        os.kill(os.getpid(), signal.SIGTERM)
        assert guard.requested
        assert guard.signum == signal.SIGTERM
    assert signal.getsignal(signal.SIGTERM) is before
