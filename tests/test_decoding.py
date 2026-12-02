"""Core correctness tests for speculative vs. greedy decoding."""

from __future__ import annotations

import random

import pytest

from app.decoding import greedy_decode, speculative_decode
from app.models import (
    EOS_ID,
    VOCAB_SIZE,
    DraftModel,
    TargetModel,
    build_tables,
)


@pytest.fixture(scope="module")
def models() -> tuple[DraftModel, TargetModel]:
    draft_table, target_table = build_tables()
    return DraftModel(table=draft_table), TargetModel(table=target_table)


def _random_prompts(count: int, seed: int = 7) -> list[list[int]]:
    rng = random.Random(seed)
    return [
        [rng.randrange(VOCAB_SIZE) for _ in range(rng.randrange(1, 9))]
        for _ in range(count)
    ]


# ---------------------------------------------------------------------------
# 1. The linchpin: batched verification == sequential greedy predictions,
#    and each position only sees the prefix + earlier candidates.
# ---------------------------------------------------------------------------

def test_batch_next_matches_sequential_next(models):
    _, target = models
    rng = random.Random(11)
    for _ in range(50):
        prompt = [rng.randrange(VOCAB_SIZE) for _ in range(rng.randrange(0, 6))]
        candidates = [rng.randrange(VOCAB_SIZE) for _ in range(rng.randrange(1, 7))]
        preds = target.batch_next(prompt, candidates)
        assert len(preds) == len(candidates) + 1
        seq = list(prompt)
        for i in range(len(candidates) + 1):
            assert int(preds[i]) == target.next_token(seq)
            if i < len(candidates):
                seq.append(candidates[i])


def test_verification_is_causal(models):
    """Changing candidate j must not change predictions at positions <= j."""
    _, target = models
    rng = random.Random(13)
    for _ in range(50):
        prompt = [rng.randrange(VOCAB_SIZE) for _ in range(rng.randrange(0, 5))]
        candidates = [rng.randrange(VOCAB_SIZE) for _ in range(5)]
        j = rng.randrange(len(candidates))
        mutated = list(candidates)
        mutated[j] = (mutated[j] + 1) % VOCAB_SIZE
        base = target.batch_next(prompt, candidates)
        other = target.batch_next(prompt, mutated)
        # positions 0..j only see the prefix and candidates before them
        assert list(base[: j + 1]) == list(other[: j + 1])


# ---------------------------------------------------------------------------
# 2. Speculative output must equal token-by-token greedy with the target.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("gamma", [1, 2, 4, 8])
@pytest.mark.parametrize("max_new_tokens", [1, 5, 16, 33, 64])
def test_speculative_matches_greedy(models, gamma, max_new_tokens):
    draft, target = models
    for prompt in _random_prompts(12):
        spec = speculative_decode(draft, target, prompt, max_new_tokens, gamma)
        ref = greedy_decode(target, prompt, max_new_tokens)
        assert spec.token_ids == ref.token_ids, (
            f"prompt={prompt} gamma={gamma} max_new={max_new_tokens}"
        )
        assert spec.stop_reason == ref.stop_reason


def test_metrics_are_consistent(models):
    draft, target = models
    for prompt in _random_prompts(20, seed=23):
        spec = speculative_decode(draft, target, prompt, 40, 4)
        # every round appends at least one token -> calls <= tokens
        assert spec.num_target_model_calls <= len(spec.token_ids)
        # per round: 1 <= verified <= gamma, and totals add up
        assert spec.num_target_model_calls == len(spec.rounds)
        assert spec.total_verified_positions == sum(
            r.verified_positions for r in spec.rounds
        )
        assert all(
            1 <= r.verified_positions <= 4 for r in spec.rounds
        )
        # tokens appended across rounds reconstruct the output
        rebuilt = [t for r in spec.rounds for t in r.appended_token_ids]
        assert rebuilt == spec.token_ids
        # speculative decoding never needs more target calls than greedy
        ref = greedy_decode(target, prompt, 40)
        assert spec.num_target_model_calls <= ref.num_target_model_calls


# ---------------------------------------------------------------------------
# 3. Stop conditions.
# ---------------------------------------------------------------------------

def _find_prompt(models, predicate, max_new=64, gamma=4):
    draft, target = models
    for first in range(VOCAB_SIZE):
        for length in (1, 2, 3):
            prompt = [first] * length
            result = speculative_decode(draft, target, prompt, max_new, gamma)
            if predicate(result):
                return prompt, result
    raise AssertionError("no prompt with the desired property found")


def test_stops_at_eos(models):
    _, target = models

    def hit_eos(res):
        return res.stop_reason == "eos"

    prompt, res = _find_prompt(models, hit_eos)
    assert res.token_ids[-1] == EOS_ID
    assert EOS_ID not in res.token_ids[:-1]  # nothing emitted after EOS
    # greedy reference agrees on the same prompt
    ref = greedy_decode(target, prompt, 64)
    assert res.token_ids == ref.token_ids


def test_stops_at_length_cap(models):
    draft, target = models

    def hit_cap(res):
        return res.stop_reason == "max_new_tokens"

    prompt, res = _find_prompt(models, hit_cap, max_new=12, gamma=4)
    assert len(res.token_ids) == 12
    ref = greedy_decode(target, prompt, 12)
    assert res.token_ids == ref.token_ids


def test_zero_max_new_tokens(models):
    draft, target = models
    res = speculative_decode(draft, target, [1, 2, 3], 0, 4)
    assert res.token_ids == []
    assert res.num_target_model_calls == 0
    assert res.total_verified_positions == 0


# ---------------------------------------------------------------------------
# 4. Both regimes actually occur: full-round matches and mid-round divergence.
# ---------------------------------------------------------------------------

def test_full_match_round_occurs(models):
    """Some round must accept every drafted candidate (plus bonus token)."""

    def full_match(res):
        return any(
            r.num_accepted == len(r.drafted_token_ids) == 4
            for r in res.rounds
        )

    _, res = _find_prompt(models, full_match)
    round_ = next(
        r for r in res.rounds
        if r.num_accepted == len(r.drafted_token_ids) == 4
    )
    # bonus token: 4 accepted + 1 extra appended in the same round
    assert len(round_.appended_token_ids) == 5


def test_mid_round_divergence_occurs(models):
    """Some round must diverge mid-way: keep a matching prefix, take the
    target model's prediction, and discard the remaining candidates."""

    def mid_divergence(res):
        return any(
            0 < r.num_accepted < len(r.drafted_token_ids) for r in res.rounds
        )

    _, res = _find_prompt(models, mid_divergence)
    round_ = next(
        r for r in res.rounds if 0 < r.num_accepted < len(r.drafted_token_ids)
    )
    # accepted prefix + exactly one correction token, rest discarded
    assert len(round_.appended_token_ids) == round_.num_accepted + 1
    assert round_.appended_token_ids[:-1] == round_.drafted_token_ids[: round_.num_accepted]
    assert round_.appended_token_ids[-1] != round_.drafted_token_ids[round_.num_accepted]


# ---------------------------------------------------------------------------
# 5. Fixed weights: rebuilding from the seed reproduces the same tables.
# ---------------------------------------------------------------------------

def test_weights_are_deterministic():
    import numpy as np

    draft_a, target_a = build_tables()
    draft_b, target_b = build_tables()
    assert np.array_equal(draft_a, draft_b)
    assert np.array_equal(target_a, target_b)
