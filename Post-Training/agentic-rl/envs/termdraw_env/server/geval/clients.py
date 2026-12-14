# SPDX-License-Identifier: BSD-3-Clause
"""OpenAI / Anthropic HTTPS judge transports (from TermDraw-Bench geval_support)."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .schema import JudgeResult


@dataclass
class TokenUsage:
    input_tokens: int
    output_tokens: int
    total_tokens: int


@dataclass
class JudgeCallResult:
    result: JudgeResult
    usage: TokenUsage


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _requests():
    try:
        import requests
    except ModuleNotFoundError as exc:
        raise RuntimeError("Missing `requests`. Install openenv-termdraw deps.") from exc
    return requests


def encode_openai_image_data_url(image_path: Path) -> str:
    mime_type = mimetypes.guess_type(image_path.name)[0] or "image/png"
    encoded = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


def encode_anthropic_image_block(image_path: Path) -> dict[str, Any]:
    media_type = mimetypes.guess_type(image_path.name)[0] or "image/png"
    encoded = base64.b64encode(image_path.read_bytes()).decode("utf-8")
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media_type, "data": encoded},
    }


def _sleep_for_retry(attempt: int) -> None:
    time.sleep(min(30.0, 1.5 * (2**attempt)))


def _extract_text_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        chunks = []
        for item in value:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                chunks.append(item["text"])
        return "\n".join(chunks).strip()
    raise RuntimeError(f"Unsupported response content format: {type(value)!r}")


def _normalize_judge_payload(payload: dict[str, Any]) -> dict[str, Any]:
    structural = payload.get("structural_observations")
    if isinstance(structural, dict):
        structural.setdefault("required_edge_labels_present", [])
        structural.setdefault("preserved_elements_present", [])
    semantics = payload.get("semantics")
    if isinstance(semantics, dict) and "semantics_score" not in semantics:
        if "semantics_score" in payload:
            semantics["semantics_score"] = payload.pop("semantics_score")
    return payload


def _parse_judge_result(json_text: str) -> JudgeResult:
    payload = json.loads(json_text)
    if not isinstance(payload, dict):
        raise RuntimeError(f"Judge response was not a JSON object: {type(payload)!r}")
    return JudgeResult.model_validate(_normalize_judge_payload(payload))


class OpenAIHTTPSJudgeClient:
    def __init__(self, api_key: str | None = None) -> None:
        requests = _requests()
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {api_key or _require_env('OPENAI_API_KEY')}",
                "Content-Type": "application/json",
            }
        )

    def create(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_retries: int = 3,
        temperature: float | None = None,
    ) -> JudgeCallResult:
        payload: dict[str, Any] = {
            "model": model,
            "input": [
                {
                    "role": "system",
                    "content": [{"type": "input_text", "text": messages[0]["content"]}],
                },
                *messages[1]["content"],
            ],
            "text": {"format": {"type": "json_object"}},
        }
        if temperature is not None:
            payload["temperature"] = temperature
        last_error: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                response = self.session.post(
                    "https://api.openai.com/v1/responses",
                    data=json.dumps(payload),
                    timeout=180,
                )
                if not response.ok:
                    raise RuntimeError(f"HTTP {response.status_code}: {response.text[:2000]}")
                data = response.json()
                json_text = data.get("output_text", "")
                if not json_text:
                    output = data.get("output", [])
                    if output and isinstance(output, list) and isinstance(output[0], dict):
                        json_text = _extract_text_content(output[0].get("content", []))
                if not json_text:
                    raise RuntimeError(f"Missing output text: {json.dumps(data)[:2000]}")
                usage = data.get("usage") or {}
                inp = int(usage.get("input_tokens") or 0)
                out = int(usage.get("output_tokens") or 0)
                return JudgeCallResult(
                    result=_parse_judge_result(json_text),
                    usage=TokenUsage(inp, out, int(usage.get("total_tokens") or inp + out)),
                )
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt >= max_retries:
                    break
                _sleep_for_retry(attempt)
        raise RuntimeError(f"OpenAI judge failed: {last_error}") from last_error


class AnthropicHTTPSJudgeClient:
    def __init__(self, api_key: str | None = None) -> None:
        requests = _requests()
        self.session = requests.Session()
        self.session.headers.update(
            {
                "x-api-key": api_key or _require_env("ANTHROPIC_API_KEY"),
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }
        )

    def create(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_retries: int = 3,
        temperature: float | None = None,
    ) -> JudgeCallResult:
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": 4096,
            "system": messages[0]["content"],
            "messages": [{"role": messages[1]["role"], "content": messages[1]["content"]}],
        }
        if temperature is not None:
            payload["temperature"] = temperature
        last_error: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                response = self.session.post(
                    "https://api.anthropic.com/v1/messages",
                    data=json.dumps(payload),
                    timeout=180,
                )
                response.raise_for_status()
                data = response.json()
                json_text = _extract_text_content(data.get("content", []))
                usage = data.get("usage") or {}
                inp = int(usage.get("input_tokens") or 0)
                out = int(usage.get("output_tokens") or 0)
                return JudgeCallResult(
                    result=_parse_judge_result(json_text),
                    usage=TokenUsage(inp, out, inp + out),
                )
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt >= max_retries:
                    break
                _sleep_for_retry(attempt)
        raise RuntimeError(f"Anthropic judge failed: {last_error}") from last_error


def create_judge_client(provider: str):
    if provider == "openai":
        return OpenAIHTTPSJudgeClient()
    if provider == "anthropic":
        return AnthropicHTTPSJudgeClient()
    raise ValueError(f"Unsupported provider: {provider}")
