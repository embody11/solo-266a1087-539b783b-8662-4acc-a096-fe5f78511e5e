"""Fixed-weight n-gram models shipped with the service.

Two "small models" are provided, both with fixed weights generated once from
a fixed seed (see ``scripts/generate_weights.py``):

* ``DraftModel``  -- a bigram table: the next token depends on the last token.
* ``TargetModel`` -- a trigram table: the next token depends on the last two
  tokens.  Its table mostly agrees with the draft table, with a fraction of
  context-dependent overrides, so drafts are often (but not always) right.

The target model verifies a whole block of candidate positions with a single
vectorised NumPy call (``TargetModel.batch_next``).  The prediction for
position ``i`` only reads the confirmed prefix and the candidates before
``i`` (causality); the test-suite enforces this property.
"""

from __future__ import annotations

import fcntl
import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Vocabulary layout
# ---------------------------------------------------------------------------
NUM_TOKENS = 64                  # regular token ids: 0..63
EOS_ID = NUM_TOKENS              # 64: end-of-sequence marker
BOS_ID = NUM_TOKENS + 1          # 65: context padding only, never generated
CONTEXT_SIZE = NUM_TOKENS + 2    # rows/cols of the trigram table
VOCAB_SIZE = NUM_TOKENS + 1      # generatable tokens: 0..63 plus EOS

WEIGHTS_SEED = 20240521          # fixed seed -> fixed weights
TARGET_OVERRIDE_PROB = 0.15      # chance a trigram cell ignores the bigram
NUM_EOS_PRECURSORS = 2           # frequent tokens wired to predict EOS
PRECURSOR_PROBE_STEPS = 256      # greedy-walk length used to find them

DRAFT_FILE = "draft_bigram.npy"
TARGET_FILE = "target_trigram.npy"

# Lock serialising startup repair across instances sharing one volume;
# the temporary suffix is used for atomic writes (write-then-rename).
WEIGHTS_LOCK_FILE = ".weights.lock"
TMP_SUFFIX = ".tmp"

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_DIR = REPO_ROOT / "weights"


class WeightError(RuntimeError):
    """A weight table is unusable and could not be repaired on startup."""


def _pick_eos_precursors(target: np.ndarray, count: int) -> list[int]:
    """Find the most frequently visited regular tokens along greedy walks.

    EOS is wired to these "precursor" tokens afterwards, so that typical
    trajectories actually reach an EOS-emitting context and terminate.
    """
    visits = np.zeros(NUM_TOKENS, dtype=np.int64)
    for start in range(NUM_TOKENS):
        seq = [start]
        for _ in range(PRECURSOR_PROBE_STEPS):
            a, b = _context_pair(seq)
            nxt = int(target[a, b])
            if nxt == EOS_ID:
                break
            seq.append(nxt)
            if nxt < NUM_TOKENS:
                visits[nxt] += 1
    # stable tie-break by token id for full determinism
    order = sorted(range(NUM_TOKENS), key=lambda t: (-visits[t], t))
    return order[:count]


def build_tables(seed: int = WEIGHTS_SEED) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically build the (draft, target) weight tables."""
    rng = np.random.default_rng(seed)

    # Draft bigram: a random regular next token per context.
    draft = rng.integers(0, NUM_TOKENS, size=CONTEXT_SIZE, dtype=np.uint8)

    # Target trigram: agree with the draft bigram except on a random subset
    # of contexts ("overrides", regular tokens only -- EOS is wired below).
    target = np.repeat(draft[None, :], CONTEXT_SIZE, axis=0)
    override = rng.random((CONTEXT_SIZE, CONTEXT_SIZE)) < TARGET_OVERRIDE_PROB
    random_tokens = rng.integers(
        0, NUM_TOKENS, size=(CONTEXT_SIZE, CONTEXT_SIZE), dtype=np.uint8
    )
    target[override] = random_tokens[override]

    # Wire EOS to the most frequently visited tokens so that greedy
    # trajectories terminate with high probability.
    for precursor in _pick_eos_precursors(target, NUM_EOS_PRECURSORS):
        draft[precursor] = EOS_ID
        target[:, precursor] = EOS_ID

    draft[BOS_ID] = rng.integers(0, NUM_TOKENS)  # empty prompt never -> EOS
    draft[EOS_ID] = EOS_ID                       # EOS is absorbing
    target[:, EOS_ID] = EOS_ID
    return draft, target


def table_sha256(table: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(table).tobytes()).hexdigest()


def _context_pair(seq: Sequence[int]) -> tuple[int, int]:
    a = seq[-2] if len(seq) >= 2 else BOS_ID
    b = seq[-1] if len(seq) >= 1 else BOS_ID
    return a, b


@dataclass(frozen=True)
class DraftModel:
    """Small bigram model used to draft candidate continuations."""

    table: np.ndarray  # shape (CONTEXT_SIZE,), uint8
    name: str = "draft-bigram"

    def next_token(self, seq: Sequence[int]) -> int:
        last = seq[-1] if seq else BOS_ID
        return int(self.table[last])

    def draft(self, prefix: Sequence[int], k: int) -> list[int]:
        """Autoregressively propose up to ``k`` tokens; stop early on EOS."""
        out: list[int] = []
        seq = list(prefix)
        for _ in range(k):
            tok = self.next_token(seq)
            out.append(tok)
            seq.append(tok)
            if tok == EOS_ID:
                break
        return out


@dataclass(frozen=True)
class TargetModel:
    """Larger trigram model whose greedy output is the ground truth."""

    table: np.ndarray  # shape (CONTEXT_SIZE, CONTEXT_SIZE), uint8
    name: str = "target-trigram"

    def next_token(self, seq: Sequence[int]) -> int:
        a, b = _context_pair(seq)
        return int(self.table[a, b])

    def batch_next(
        self, prefix: Sequence[int], candidates: Sequence[int]
    ) -> np.ndarray:
        """Verify ``len(candidates)`` positions with ONE vectorised NumPy call.

        Returns ``preds`` of length ``len(candidates) + 1`` where ``preds[i]``
        is the greedy next token after ``prefix + candidates[:i]``.  The
        prediction for position ``i`` only sees the confirmed prefix and the
        candidates before ``i`` -- exactly what causal verification requires.
        """
        k = len(candidates)
        n = len(prefix)
        full = list(prefix) + list(candidates)
        prev1 = np.empty(k + 1, dtype=np.int64)
        prev2 = np.empty(k + 1, dtype=np.int64)
        for i in range(k + 1):
            p = n + i  # position being predicted (index into ``full``)
            prev1[i] = full[p - 1] if p - 1 >= 0 else BOS_ID
            prev2[i] = full[p - 2] if p - 2 >= 0 else BOS_ID
        # The single batched call: one fancy-index over the trigram table
        # produces the predictions for all k + 1 positions at once.
        return self.table[prev2, prev1]


# ---------------------------------------------------------------------------
# Weight loading / validation / repair
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _WeightSpec:
    filename: str
    expected_shape: tuple[int, ...]
    expected_dtype: np.dtype
    table_index: int  # position of this table in the tuple returned by build_tables


def _weight_specs() -> list[_WeightSpec]:
    return [
        _WeightSpec(DRAFT_FILE, (CONTEXT_SIZE,), np.dtype(np.uint8), 0),
        _WeightSpec(
            TARGET_FILE, (CONTEXT_SIZE, CONTEXT_SIZE), np.dtype(np.uint8), 1
        ),
    ]


def _load_validated(path: Path, spec: _WeightSpec) -> np.ndarray | None:
    """Load ``path`` and validate shape/dtype.

    Returns the table when the file is intact; returns ``None`` when the file
    is missing, unreadable (e.g. truncated by an interrupted write) or does not
    match the expected layout. Never raises on a corrupt file.
    """
    if not path.exists():
        return None
    try:
        table = np.load(path)
    except (OSError, ValueError, EOFError) as exc:
        log.warning("weight file %s is unreadable (%s); treating as missing",
                    path, exc)
        return None
    if (
        not isinstance(table, np.ndarray)
        or table.shape != spec.expected_shape
        or table.dtype != spec.expected_dtype
    ):
        log.warning(
            "weight file %s has unexpected layout shape=%r dtype=%r; "
            "expected shape=%r dtype=%r",
            path,
            getattr(table, "shape", None),
            getattr(table, "dtype", None),
            spec.expected_shape,
            spec.expected_dtype,
        )
        return None
    return table


def _atomic_save(path: Path, table: np.ndarray) -> None:
    """Write ``table`` to ``path`` atomically: temp file + fsync + rename."""
    tmp = path.with_name(path.name + TMP_SUFFIX)
    try:
        with open(tmp, "wb") as fh:
            np.save(fh, table)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def _cleanup_stale_tmp_files(weights_dir: Path) -> None:
    """Remove leftovers of an interrupted atomic write (under the lock)."""
    for tmp in weights_dir.glob("*" + TMP_SUFFIX):
        try:
            tmp.unlink()
        except OSError as exc:
            log.warning("could not remove stale temp file %s: %s", tmp, exc)


def ensure_weights(
    weights_dir: Path | str, seed: int = WEIGHTS_SEED
) -> None:
    """Ensure both weight tables are present and valid, repairing in place.

    Repair rules:

    * An intact table is **never** rewritten -- it is preserved byte for byte.
    * A missing, truncated or otherwise invalid table is rebuilt from the
      fixed seed and written atomically (temp file, ``fsync``, ``os.replace``),
      so an interrupted write can never leave a half-written table behind.
    * A cross-process advisory lock (``.weights.lock``) serialises repair
      across instances sharing one volume. Concurrent instances only ever load
      complete files, and each damaged table is repaired at most once.
    * If repair is impossible (read-only mount, I/O error, ...) a
      :class:`WeightError` naming the affected table(s) is raised so the
      instance can abort startup and be restarted with the same volume after
      the fault is cleared.
    """
    weights_dir = Path(weights_dir)
    specs = _weight_specs()

    # Fast path (also the read-only-mount path): everything valid, no file is
    # created or modified and no lock is taken.
    damaged = [
        spec
        for spec in specs
        if _load_validated(weights_dir / spec.filename, spec) is None
    ]
    if not damaged:
        return

    affected = ", ".join(spec.filename for spec in damaged)
    log.warning("weight repair required under %s; affected table(s): %s",
                weights_dir, affected)

    try:
        weights_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise WeightError(
            f"cannot access weights directory {weights_dir} while repairing "
            f"table(s) {affected}: {exc}"
        ) from exc

    lock_path = weights_dir / WEIGHTS_LOCK_FILE
    try:
        lock_fh = open(lock_path, "a+b")
    except OSError as exc:
        raise WeightError(
            f"cannot create repair lock {lock_path} while repairing "
            f"table(s) {affected}: {exc}"
        ) from exc

    with lock_fh:
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        except OSError as exc:
            raise WeightError(
                f"cannot acquire repair lock {lock_path} while repairing "
                f"table(s) {affected}: {exc}"
            ) from exc

        # A peer instance may have completed the repair while we waited for
        # the lock; re-check every table and only rebuild what is still bad.
        _cleanup_stale_tmp_files(weights_dir)
        rebuilt = build_tables(seed)
        for spec in specs:
            path = weights_dir / spec.filename
            if _load_validated(path, spec) is not None:
                continue  # intact table: never touch it
            log.warning("rebuilding %s from seed %d", path, seed)
            try:
                _atomic_save(path, rebuilt[spec.table_index])
            except OSError as exc:
                raise WeightError(
                    f"failed to repair weight table {path}: {exc}"
                ) from exc
            if _load_validated(path, spec) is None:
                raise WeightError(
                    f"repaired weight table {path} failed validation after write"
                )
            log.info("repaired weight table %s", path)


def save_weights(weights_dir: Path | str, seed: int = WEIGHTS_SEED) -> tuple[Path, Path]:
    """(Re)generate both tables from the seed; each write is atomic."""
    weights_dir = Path(weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    draft, target = build_tables(seed)
    draft_path = weights_dir / DRAFT_FILE
    target_path = weights_dir / TARGET_FILE
    _atomic_save(draft_path, draft)
    _atomic_save(target_path, target)
    return draft_path, target_path


def load_models(weights_dir: Path | str | None = None) -> tuple[DraftModel, TargetModel]:
    """Load the fixed weights, repairing missing/damaged tables on startup.

    Intact tables are preserved byte for byte; only missing or truncated
    tables are rebuilt from the fixed seed (see :func:`ensure_weights`).
    Raises :class:`WeightError` (naming the affected table) if repair is
    impossible, in which case startup must abort.
    """
    weights_dir = Path(weights_dir) if weights_dir else DEFAULT_WEIGHTS_DIR
    ensure_weights(weights_dir)

    tables: list[np.ndarray] = []
    for spec in _weight_specs():
        path = weights_dir / spec.filename
        table = _load_validated(path, spec)
        if table is None:
            raise WeightError(
                f"weight table {path} is missing or invalid after repair"
            )
        tables.append(table)
    return DraftModel(table=tables[0]), TargetModel(table=tables[1])
