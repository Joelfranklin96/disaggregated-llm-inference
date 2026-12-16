"""Request rewriting for vLLM's NixlConnector P/D flow.

Mirrors vLLM's reference proxy (tests/v1/kv_connector/nixl_integration/toy_proxy_server.py
at v0.35.0): the prefill request asks for one token and marks the KV cache for remote
decode; the decode request carries the ``kv_transfer_params`` returned by prefill.
"""

from __future__ import annotations

import copy
from typing import Any

# Sampling args the prefill instance rejects; they are restored on the decode request.
_PREFILL_UNSUPPORTED = ("min_tokens", "min_completion_tokens")


def prefill_body(request: dict[str, Any]) -> dict[str, Any]:
    body = copy.deepcopy(request)
    body["kv_transfer_params"] = {
        "do_remote_decode": True,
        "do_remote_prefill": False,
        "remote_engine_id": None,
        "remote_block_ids": None,
        "remote_host": None,
        "remote_port": None,
    }
    body["stream"] = False
    body["max_tokens"] = 1
    if "max_completion_tokens" in body:
        body["max_completion_tokens"] = 1
    body.pop("stream_options", None)
    for key in _PREFILL_UNSUPPORTED:
        body.pop(key, None)
    return body


def decode_body(request: dict[str, Any], prefill_response: dict[str, Any]) -> dict[str, Any]:
    body = copy.deepcopy(request)
    kv_params = prefill_response.get("kv_transfer_params")
    if kv_params:
        body["kv_transfer_params"] = kv_params
    return body


def completion_text(response: dict[str, Any]) -> str:
    choice = response["choices"][0]
    if "text" in choice:
        return choice["text"]
    return choice["message"]["content"]
