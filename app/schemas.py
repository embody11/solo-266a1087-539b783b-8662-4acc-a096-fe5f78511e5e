"""Request/response schemas for the decoding endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from .models import VOCAB_SIZE


def _check_token_ids(ids: list[int]) -> list[int]:
    for tok in ids:
        if not 0 <= tok < VOCAB_SIZE:
            raise ValueError(f"token id {tok} out of range [0, {VOCAB_SIZE})")
    return ids


class SpeculativeDecodeRequest(BaseModel):
    """Inputs provided by the inference engineer."""

    prompt_token_ids: list[int] = Field(
        ..., max_length=1024, description="prompt as token ids"
    )
    max_new_tokens: int = Field(
        ..., ge=0, le=512, description="generation length cap"
    )
    max_positions_per_round: int = Field(
        ..., ge=1, le=64,
        description="max candidate positions verified per round (gamma)",
    )

    _valid_ids = field_validator("prompt_token_ids")(_check_token_ids)


class GreedyDecodeRequest(BaseModel):
    prompt_token_ids: list[int] = Field(..., max_length=1024)
    max_new_tokens: int = Field(..., ge=0, le=512)

    _valid_ids = field_validator("prompt_token_ids")(_check_token_ids)


class RoundTraceOut(BaseModel):
    round_index: int
    drafted_token_ids: list[int]
    num_accepted: int
    appended_token_ids: list[int]
    verified_positions: int


class SpeculativeDecodeResponse(BaseModel):
    token_ids: list[int]
    num_tokens: int
    stop_reason: Literal["eos", "max_new_tokens"]
    num_target_model_calls: int
    total_verified_positions: int
    num_draft_model_calls: int
    rounds: list[RoundTraceOut]


class GreedyDecodeResponse(BaseModel):
    token_ids: list[int]
    num_tokens: int
    stop_reason: Literal["eos", "max_new_tokens"]
    num_target_model_calls: int


class ModelCard(BaseModel):
    name: str
    kind: str
    table_shape: list[int]
    num_parameters: int
    weights_file: str
    sha256: str


class ModelsInfoResponse(BaseModel):
    vocab_size: int
    eos_token_id: int
    bos_token_id: int
    weights_seed: int
    draft: ModelCard
    target: ModelCard
