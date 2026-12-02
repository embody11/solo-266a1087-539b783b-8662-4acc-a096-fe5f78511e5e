"""Greedy speculative decoding on top of the fixed-weight n-gram models.

Algorithm (per round):

1. The draft model autoregressively proposes up to ``gamma`` candidate
   tokens (``gamma`` = max positions verified per round, capped by the
   remaining generation budget; drafting stops early if EOS is drafted).
2. The target model verifies all candidate positions with ONE batched
   NumPy call, seeing only the confirmed prefix and earlier candidates.
3. The longest matching prefix of candidates is accepted.  On the first
   mismatch the target model's prediction at that position is appended and
   the remaining candidates are discarded; if every candidate matches, the
   target's next prediction rides along as a free "bonus" token.
4. The next round continues from the confirmed sequence.  Decoding stops
   at EOS or when the generation-length cap is reached.

Because every emitted token is the target model's greedy prediction given
the tokens before it, the output is identical to plain greedy decoding
with the target model (verified by the test-suite).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .models import EOS_ID, DraftModel, TargetModel

STOP_EOS = "eos"
STOP_MAX_NEW_TOKENS = "max_new_tokens"


@dataclass
class RoundTrace:
    round_index: int
    drafted_token_ids: list[int]
    num_accepted: int            # drafted tokens that matched the target
    appended_token_ids: list[int]  # accepted + correction/bonus (EOS-truncated)
    verified_positions: int      # candidate positions checked this round


@dataclass
class DecodeResult:
    token_ids: list[int]
    stop_reason: str
    num_target_model_calls: int
    total_verified_positions: int
    num_draft_model_calls: int
    rounds: list[RoundTrace] = field(default_factory=list)


def _validate(prompt: Sequence[int], vocab_size: int) -> None:
    for tok in prompt:
        if not 0 <= int(tok) < vocab_size:
            raise ValueError(f"prompt token id {tok} out of range [0, {vocab_size})")


def speculative_decode(
    draft: DraftModel,
    target: TargetModel,
    prompt_token_ids: Sequence[int],
    max_new_tokens: int,
    max_positions_per_round: int,
) -> DecodeResult:
    """Run greedy speculative decoding; output matches target-model greedy."""
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")
    if max_positions_per_round < 1:
        raise ValueError("max_positions_per_round must be >= 1")
    _validate(prompt_token_ids, vocab_size=EOS_ID + 1)

    seq = list(prompt_token_ids)      # confirmed sequence (prompt + accepted)
    generated: list[int] = []
    rounds: list[RoundTrace] = []
    num_target_calls = 0
    num_draft_calls = 0
    total_verified = 0
    stop_reason = STOP_MAX_NEW_TOKENS

    while len(generated) < max_new_tokens:
        remaining = max_new_tokens - len(generated)
        k = min(max_positions_per_round, remaining)

        # 1) draft proposes candidates (autoregressive, stops early on EOS)
        candidates = draft.draft(seq, k)
        num_draft_calls += len(candidates)

        # 2) target verifies all candidate positions in one batched call
        preds = target.batch_next(seq, candidates)
        num_target_calls += 1
        total_verified += len(candidates)

        # 3) accept the longest matching prefix of candidates
        num_accepted = 0
        for i, cand in enumerate(candidates):
            if int(preds[i]) == cand:
                num_accepted += 1
            else:
                break
        appended = list(candidates[:num_accepted])
        # correction on mismatch, or bonus token when everything matched;
        # only appended if the length cap still leaves room
        if len(generated) + num_accepted < max_new_tokens:
            appended.append(int(preds[num_accepted]))

        # stop at the first EOS: anything drafted past it is discarded
        if EOS_ID in appended:
            appended = appended[: appended.index(EOS_ID) + 1]
            stop_reason = STOP_EOS

        generated.extend(appended)
        seq.extend(appended)
        rounds.append(
            RoundTrace(
                round_index=len(rounds),
                drafted_token_ids=list(candidates),
                num_accepted=num_accepted,
                appended_token_ids=list(appended),
                verified_positions=len(candidates),
            )
        )
        if stop_reason == STOP_EOS:
            break

    return DecodeResult(
        token_ids=generated,
        stop_reason=stop_reason,
        num_target_model_calls=num_target_calls,
        total_verified_positions=total_verified,
        num_draft_model_calls=num_draft_calls,
        rounds=rounds,
    )


def greedy_decode(
    target: TargetModel,
    prompt_token_ids: Sequence[int],
    max_new_tokens: int,
) -> DecodeResult:
    """Reference decoder: plain token-by-token greedy with the target model."""
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be >= 0")
    _validate(prompt_token_ids, vocab_size=EOS_ID + 1)

    seq = list(prompt_token_ids)
    generated: list[int] = []
    num_target_calls = 0
    stop_reason = STOP_MAX_NEW_TOKENS
    while len(generated) < max_new_tokens:
        tok = target.next_token(seq)
        num_target_calls += 1
        seq.append(tok)
        generated.append(tok)
        if tok == EOS_ID:
            stop_reason = STOP_EOS
            break
    return DecodeResult(
        token_ids=generated,
        stop_reason=stop_reason,
        num_target_model_calls=num_target_calls,
        total_verified_positions=num_target_calls,  # one position per call
        num_draft_model_calls=0,
        rounds=[],
    )
