"""API-level tests using FastAPI's TestClient."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models import EOS_ID, VOCAB_SIZE


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as c:
        yield c


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_models_info(client):
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    info = resp.json()
    assert info["vocab_size"] == VOCAB_SIZE
    assert info["eos_token_id"] == EOS_ID
    assert info["draft"]["kind"] == "bigram-table"
    assert info["target"]["kind"] == "trigram-table"
    assert len(info["draft"]["sha256"]) == 64
    assert len(info["target"]["sha256"]) == 64


def test_speculative_decode_happy_path(client):
    resp = client.post(
        "/v1/speculative-decode",
        json={
            "prompt_token_ids": [5, 12, 7],
            "max_new_tokens": 24,
            "max_positions_per_round": 4,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["num_tokens"] == len(body["token_ids"])
    assert body["stop_reason"] in ("eos", "max_new_tokens")
    assert body["num_target_model_calls"] == len(body["rounds"])
    assert body["total_verified_positions"] == sum(
        r["verified_positions"] for r in body["rounds"]
    )
    assert body["num_target_model_calls"] <= body["num_tokens"]


def test_speculative_matches_greedy_via_api(client):
    payload = {"prompt_token_ids": [5, 12, 7], "max_new_tokens": 32}
    spec = client.post(
        "/v1/speculative-decode",
        json={**payload, "max_positions_per_round": 6},
    ).json()
    ref = client.post("/v1/greedy-decode", json=payload).json()
    assert spec["token_ids"] == ref["token_ids"]
    assert spec["stop_reason"] == ref["stop_reason"]
    # greedy needs one target call per token; speculative needs fewer or equal
    assert spec["num_target_model_calls"] <= ref["num_target_model_calls"]


@pytest.mark.parametrize(
    "payload",
    [
        {"prompt_token_ids": [VOCAB_SIZE], "max_new_tokens": 4,
         "max_positions_per_round": 2},          # token id out of range
        {"prompt_token_ids": [-1], "max_new_tokens": 4,
         "max_positions_per_round": 2},          # negative token id
        {"prompt_token_ids": [1], "max_new_tokens": 4,
         "max_positions_per_round": 0},          # gamma must be >= 1
        {"prompt_token_ids": [1], "max_new_tokens": -3,
         "max_positions_per_round": 2},          # negative length cap
    ],
)
def test_speculative_decode_validation_errors(client, payload):
    resp = client.post("/v1/speculative-decode", json=payload)
    assert resp.status_code == 422


def test_empty_prompt_uses_bos_context(client):
    resp = client.post(
        "/v1/speculative-decode",
        json={
            "prompt_token_ids": [],
            "max_new_tokens": 8,
            "max_positions_per_round": 3,
        },
    )
    assert resp.status_code == 200
    assert len(resp.json()["token_ids"]) >= 1
