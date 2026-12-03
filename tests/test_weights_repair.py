"""Startup weight-table repair: validation, byte preservation, locking.

These tests exercise ``ensure_weights`` / ``load_models`` against temporary
weight directories; the tables shipped under ``weights/`` are never touched.
"""

from __future__ import annotations

import hashlib
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from app.models import (
    DRAFT_FILE,
    TARGET_FILE,
    WEIGHTS_LOCK_FILE,
    WEIGHTS_SEED,
    WeightError,
    build_tables,
    ensure_weights,
    load_models,
    save_weights,
    table_sha256,
)


@pytest.fixture()
def volume(tmp_path: Path) -> Path:
    vol = tmp_path / "volume"
    save_weights(vol)
    return vol


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _seed_tables() -> tuple[np.ndarray, np.ndarray]:
    return build_tables(WEIGHTS_SEED)


# ---------------------------------------------------------------------------
# 1. Intact tables are never rewritten, even when the other table is repaired.
# ---------------------------------------------------------------------------

def test_missing_draft_preserves_target_byte_for_byte(volume: Path):
    target_path = volume / TARGET_FILE
    target_before = target_path.read_bytes()
    target_inode = target_path.stat().st_ino

    (volume / DRAFT_FILE).unlink()
    ensure_weights(volume)

    assert target_path.read_bytes() == target_before
    assert target_path.stat().st_ino == target_inode  # not even renamed into place

    draft, target = load_models(volume)
    seed_draft, seed_target = _seed_tables()
    assert np.array_equal(draft.table, seed_draft)
    assert np.array_equal(target.table, seed_target)


def test_missing_target_preserves_draft_byte_for_byte(volume: Path):
    draft_path = volume / DRAFT_FILE
    draft_before = draft_path.read_bytes()
    draft_inode = draft_path.stat().st_ino

    (volume / TARGET_FILE).unlink()
    ensure_weights(volume)

    assert draft_path.read_bytes() == draft_before
    assert draft_path.stat().st_ino == draft_inode

    draft, target = load_models(volume)
    seed_draft, seed_target = _seed_tables()
    assert np.array_equal(draft.table, seed_draft)
    assert np.array_equal(target.table, seed_target)


def test_both_tables_intact_creates_no_files(volume: Path):
    before = {p.name: _sha(p) for p in volume.iterdir()}
    ensure_weights(volume)  # read-only fast path: no repair, no lock file
    after = {p.name: _sha(p) for p in volume.iterdir()}
    assert before == after
    assert not (volume / WEIGHTS_LOCK_FILE).exists()


def test_existing_intact_table_is_not_seed_clobbered(tmp_path: Path):
    """A valid but non-seed table must survive repair of the other table."""
    vol = tmp_path / "volume"
    vol.mkdir()
    seed_draft, seed_target = _seed_tables()

    # Intact layout (right shape/dtype) but deliberately different contents.
    custom_draft = (seed_draft.astype(np.uint16) * 0 + 7).astype(np.uint8)
    np.save(vol / DRAFT_FILE, custom_draft)
    ensure_weights(vol)  # target missing -> only target is rebuilt

    loaded_draft, _ = load_models(vol)
    assert np.array_equal(loaded_draft.table, custom_draft)
    assert not np.array_equal(loaded_draft.table, seed_draft)


# ---------------------------------------------------------------------------
# 2. Truncated / corrupt tables are rebuilt from the seed.
# ---------------------------------------------------------------------------

def test_truncated_draft_is_repaired(volume: Path):
    draft_path = volume / DRAFT_FILE
    target_before = (volume / TARGET_FILE).read_bytes()

    # Simulate an interrupted write: header plus only part of the payload.
    data = draft_path.read_bytes()
    draft_path.write_bytes(data[: len(data) // 2])

    ensure_weights(volume)

    draft, target = load_models(volume)
    seed_draft, seed_target = _seed_tables()
    assert np.array_equal(draft.table, seed_draft)
    assert np.array_equal(target.table, seed_target)
    assert (volume / TARGET_FILE).read_bytes() == target_before
    assert not list(volume.glob("*.tmp"))


def test_truncated_target_is_repaired(volume: Path):
    target_path = volume / TARGET_FILE
    data = target_path.read_bytes()
    target_path.write_bytes(data[:200])  # header partially present

    ensure_weights(volume)

    _, target = load_models(volume)
    _, seed_target = _seed_tables()
    assert np.array_equal(target.table, seed_target)


def test_wrong_shape_table_is_repaired(tmp_path: Path):
    vol = tmp_path / "volume"
    vol.mkdir()
    np.save(vol / DRAFT_FILE, np.zeros(3, dtype=np.uint8))  # wrong shape
    ensure_weights(vol)
    draft, _ = load_models(vol)
    seed_draft, _ = _seed_tables()
    assert np.array_equal(draft.table, seed_draft)


def test_repaired_tables_match_repo_shipped_weights(volume: Path):
    shipped_draft, shipped_target = load_models(
        Path(__file__).resolve().parent.parent / "weights"
    )
    (volume / DRAFT_FILE).unlink()
    (volume / TARGET_FILE).unlink()
    ensure_weights(volume)
    draft, target = load_models(volume)
    assert table_sha256(draft.table) == table_sha256(shipped_draft.table)
    assert table_sha256(target.table) == table_sha256(shipped_target.table)


# ---------------------------------------------------------------------------
# 3. Read-only mount: both tables present -> works; any repair needed -> fails.
# ---------------------------------------------------------------------------

def test_read_only_mount_with_both_tables_succeeds(volume: Path):
    os.chmod(volume, 0o555)
    try:
        ensure_weights(volume)  # must not open the directory for writing
        draft, target = load_models(volume)
        assert draft.table.shape == (66,)
        assert target.table.shape == (66, 66)
    finally:
        os.chmod(volume, 0o755)
    assert not (volume / WEIGHTS_LOCK_FILE).exists()


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses permission bits")
def test_read_only_mount_with_missing_table_raises(volume: Path):
    (volume / DRAFT_FILE).unlink()
    os.chmod(volume, 0o555)
    try:
        with pytest.raises(WeightError, match=DRAFT_FILE):
            ensure_weights(volume)
        # nothing half-written must be left behind
        assert not (volume / DRAFT_FILE).exists()
        assert not list(volume.glob("*.tmp"))
    finally:
        os.chmod(volume, 0o755)


# ---------------------------------------------------------------------------
# 4. Write failure: named table, abort; the same volume restarts afterwards.
# ---------------------------------------------------------------------------

def test_write_failure_reports_affected_table_and_aborts(
    volume: Path, monkeypatch: pytest.MonkeyPatch
):
    (volume / DRAFT_FILE).unlink()

    def boom(*args, **kwargs):  # simulate a disk/quota failure mid-write
        raise OSError("simulated write failure")

    monkeypatch.setattr("app.models.os.replace", boom)

    with pytest.raises(WeightError) as exc_info:
        ensure_weights(volume)
    assert DRAFT_FILE in str(exc_info.value)

    # Recovery: fault cleared, restarting with the same volume succeeds.
    monkeypatch.undo()
    ensure_weights(volume)
    draft, target = load_models(volume)
    seed_draft, seed_target = _seed_tables()
    assert np.array_equal(draft.table, seed_draft)
    assert np.array_equal(target.table, seed_target)
    assert not list(volume.glob("*.tmp"))


def test_lock_failure_reports_affected_tables(
    volume: Path, monkeypatch: pytest.MonkeyPatch
):
    (volume / DRAFT_FILE).unlink()
    (volume / TARGET_FILE).unlink()

    real_open = open

    def fake_open(path, *args, **kwargs):
        if Path(path).name == WEIGHTS_LOCK_FILE:
            raise OSError("simulated lock failure")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)
    with pytest.raises(WeightError) as exc_info:
        ensure_weights(volume)
    message = str(exc_info.value)
    assert DRAFT_FILE in message and TARGET_FILE in message


# ---------------------------------------------------------------------------
# 5. Concurrent startups sharing one volume.
# ---------------------------------------------------------------------------

def test_concurrent_repair_runs_once_and_all_load_identical_tables(
    tmp_path: Path,
):
    vol = tmp_path / "volume"
    vol.mkdir()  # start empty: every instance sees both tables missing
    n_instances = 8
    hashes: list[tuple[str, str]] = []
    failures: list[Exception] = []

    def start_instance() -> tuple[str, str]:
        ensure_weights(vol)
        draft, target = load_models(vol)
        return table_sha256(draft.table), table_sha256(target.table)

    with ThreadPoolExecutor(max_workers=n_instances) as pool:
        futures = [pool.submit(start_instance) for _ in range(n_instances)]
        for fut in futures:
            try:
                hashes.append(fut.result())
            except Exception as exc:  # pragma: no cover - failure path
                failures.append(exc)

    assert failures == []
    assert len(hashes) == n_instances
    assert len(set(hashes)) == 1  # every instance loaded the same pair

    seed_draft, seed_target = _seed_tables()
    assert hashes[0] == (
        table_sha256(seed_draft),
        table_sha256(seed_target),
    )
    assert not list(vol.glob("*.tmp"))
    assert (vol / WEIGHTS_LOCK_FILE).exists()


def test_concurrent_repair_with_truncated_file(tmp_path: Path):
    vol = tmp_path / "volume"
    save_weights(vol)
    target_path = vol / TARGET_FILE
    target_path.write_bytes(target_path.read_bytes()[:300])  # truncated

    results: list[bool] = []
    barrier = threading.Barrier(6)

    def start_instance() -> None:
        barrier.wait()  # maximise contention at the repair point
        ensure_weights(vol)
        _, target = load_models(vol)
        _, seed_target = _seed_tables()
        results.append(np.array_equal(target.table, seed_target))

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda _: start_instance(), range(6)))

    assert results == [True] * 6


def test_greedy_output_identical_across_instances_after_partial_repair(
    volume: Path,
):
    """Only the draft table was repaired; the original target stays in use."""
    from app.decoding import greedy_decode

    target_bytes_before = (volume / TARGET_FILE).read_bytes()
    (volume / DRAFT_FILE).unlink()
    ensure_weights(volume)
    assert (volume / TARGET_FILE).read_bytes() == target_bytes_before

    _, repaired_target = load_models(volume)
    _, shipped_target = load_models(
        Path(__file__).resolve().parent.parent / "weights"
    )
    for prompt in ([0], [5, 12, 7], [63, 1, 1], []):
        assert (
            greedy_decode(repaired_target, prompt, 48).token_ids
            == greedy_decode(shipped_target, prompt, 48).token_ids
        )


def test_api_startup_aborts_when_repair_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from fastapi.testclient import TestClient

    from app.main import app

    vol = tmp_path / "volume"
    save_weights(vol)
    (vol / DRAFT_FILE).unlink()
    monkeypatch.setenv("WEIGHTS_DIR", str(vol))

    def boom(*args, **kwargs):
        raise OSError("simulated write failure")

    monkeypatch.setattr("app.models.os.replace", boom)

    with pytest.raises(WeightError, match=DRAFT_FILE):
        with TestClient(app):
            pass  # lifespan must propagate the failure; app never becomes ready
