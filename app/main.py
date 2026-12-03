"""FastAPI app: speculative-decoding trial endpoints."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI

from . import __version__
from .decoding import greedy_decode, speculative_decode
from .models import (
    BOS_ID,
    DRAFT_FILE,
    EOS_ID,
    TARGET_FILE,
    VOCAB_SIZE,
    WEIGHTS_SEED,
    WeightError,
    load_models,
    table_sha256,
)
from .schemas import (
    GreedyDecodeRequest,
    GreedyDecodeResponse,
    ModelCard,
    ModelsInfoResponse,
    RoundTraceOut,
    SpeculativeDecodeRequest,
    SpeculativeDecodeResponse,
)


log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    weights_dir = os.environ.get("WEIGHTS_DIR")
    try:
        app.state.draft, app.state.target = load_models(
            Path(weights_dir) if weights_dir else None
        )
    except WeightError as exc:
        # Repair failed (e.g. read-only volume or I/O error): abort startup so
        # the orchestrator can surface the failure and restart the instance
        # with the same volume after the fault has been cleared.
        log.critical("weight table repair failed, aborting startup: %s", exc)
        raise
    yield


app = FastAPI(
    title="Speculative Decoding Trial",
    version=__version__,
    description=(
        "Draft model proposes a continuation; the target model verifies "
        "multiple positions per round with a single batched NumPy call. "
        "Output is identical to token-by-token greedy decoding with the "
        "target model."
    ),
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/v1/models", response_model=ModelsInfoResponse)
def models_info() -> ModelsInfoResponse:
    draft, target = app.state.draft, app.state.target
    return ModelsInfoResponse(
        vocab_size=VOCAB_SIZE,
        eos_token_id=EOS_ID,
        bos_token_id=BOS_ID,
        weights_seed=WEIGHTS_SEED,
        draft=ModelCard(
            name=draft.name,
            kind="bigram-table",
            table_shape=list(draft.table.shape),
            num_parameters=int(draft.table.size),
            weights_file=DRAFT_FILE,
            sha256=table_sha256(draft.table),
        ),
        target=ModelCard(
            name=target.name,
            kind="trigram-table",
            table_shape=list(target.table.shape),
            num_parameters=int(target.table.size),
            weights_file=TARGET_FILE,
            sha256=table_sha256(target.table),
        ),
    )


@app.post("/v1/speculative-decode", response_model=SpeculativeDecodeResponse)
def speculative_decode_endpoint(
    req: SpeculativeDecodeRequest,
) -> SpeculativeDecodeResponse:
    result = speculative_decode(
        app.state.draft,
        app.state.target,
        req.prompt_token_ids,
        req.max_new_tokens,
        req.max_positions_per_round,
    )
    return SpeculativeDecodeResponse(
        token_ids=result.token_ids,
        num_tokens=len(result.token_ids),
        stop_reason=result.stop_reason,  # type: ignore[arg-type]
        num_target_model_calls=result.num_target_model_calls,
        total_verified_positions=result.total_verified_positions,
        num_draft_model_calls=result.num_draft_model_calls,
        rounds=[RoundTraceOut(**asdict(r)) for r in result.rounds],
    )


@app.post("/v1/greedy-decode", response_model=GreedyDecodeResponse)
def greedy_decode_endpoint(req: GreedyDecodeRequest) -> GreedyDecodeResponse:
    """Reference endpoint: plain greedy decoding with the target model only."""
    result = greedy_decode(
        app.state.target, req.prompt_token_ids, req.max_new_tokens
    )
    return GreedyDecodeResponse(
        token_ids=result.token_ids,
        num_tokens=len(result.token_ids),
        stop_reason=result.stop_reason,  # type: ignore[arg-type]
        num_target_model_calls=result.num_target_model_calls,
    )
