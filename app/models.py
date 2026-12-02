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

import hashlib
import logging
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

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS_DIR = REPO_ROOT / "weights"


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
# Weight loading / generation
# ---------------------------------------------------------------------------

def save_weights(weights_dir: Path | str, seed: int = WEIGHTS_SEED) -> tuple[Path, Path]:
    weights_dir = Path(weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    draft, target = build_tables(seed)
    draft_path = weights_dir / DRAFT_FILE
    target_path = weights_dir / TARGET_FILE
    np.save(draft_path, draft)
    np.save(target_path, target)
    return draft_path, target_path


def load_models(weights_dir: Path | str | None = None) -> tuple[DraftModel, TargetModel]:
    """Load the fixed weights; regenerate them from the fixed seed if missing."""
    weights_dir = Path(weights_dir) if weights_dir else DEFAULT_WEIGHTS_DIR
    draft_path = weights_dir / DRAFT_FILE
    target_path = weights_dir / TARGET_FILE
    if not (draft_path.exists() and target_path.exists()):
        log.warning("weights missing under %s; regenerating from seed %d",
                    weights_dir, WEIGHTS_SEED)
        save_weights(weights_dir)
    draft = DraftModel(table=np.load(draft_path))
    target = TargetModel(table=np.load(target_path))
    return draft, target
