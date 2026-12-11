from __future__ import annotations

import asyncio
import base64
import inspect
import json
import math
import random
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import blake2b
from typing import Any

import httpx
from loguru import logger

from ...auth import resolve_novelai_access_token
from ...config import ProviderConfig
from ...contracts import NovelAIRawPayload, NovelAIRawResult, RetryRecord
from ...errors import ProviderError, RateLimitError
from .browser import BROWSER_HEADERS, RELAY_DEFAULT_HEADERS, is_relay_base_url, trace_headers
from .decode import extract_zip_images
from .payloads import AUTH_URL, BASE_URL

try:
    from curl_cffi import CurlMime
    from curl_cffi import requests as curl_requests
    from curl_cffi.requests.exceptions import Timeout as CurlTimeoutException
except ImportError:  # pragma: no cover - fallback tested via monkeypatch
    CurlMime = None  # type: ignore[assignment]
    curl_requests = None  # type: ignore[assignment]
    CurlTimeoutException = None  # type: ignore[assignment]

# 显式传输层开关：默认启用 curl_cffi 浏览器 TLS/HTTP2 指纹；设 "httpx" 可切回原实现
DEFAULT_NOVELAI_TRANSPORT = "curl_cffi"
DEFAULT_NOVELAI_IMPERSONATE = "chrome"

_TIMEOUT_EXCEPTIONS: tuple[type[Exception], ...] = (
    (httpx.TimeoutException, CurlTimeoutException)
    if CurlTimeoutException is not None
    else (httpx.TimeoutException,)
)


def _has_h2() -> bool:
    try:
        import h2  # noqa: F401
        return True
    except ImportError:
        return False


def _build_curl_mime(files: list[tuple[str, tuple[str, bytes, str]]]) -> Any:
    if CurlMime is None:
        raise RuntimeError("curl_cffi.CurlMime is unavailable")

    class _TrackedCurlMime(CurlMime):  # type: ignore[misc, valid-type]
        def __init__(self) -> None:
            super().__init__()
            self.parts_meta: list[tuple[str, tuple[str, bytes, str]]] = []

    mp = _TrackedCurlMime()
    for field_name, file_tuple in files:
        filename, data, content_type = file_tuple
        mp.addpart(
            name=field_name,
            filename=filename,
            data=data,
            content_type=content_type,
        )
        mp.parts_meta.append((field_name, file_tuple))
    return mp


def _parse_retry_after_seconds(headers: Any) -> float | None:
    if not headers:
        return None
    raw_value: Any = None
    if hasattr(headers, "get"):
        raw_value = headers.get("Retry-After")
        if raw_value is None:
            raw_value = headers.get("retry-after")
    if raw_value is None and hasattr(headers, "items"):
        for key, value in headers.items():
            if str(key).lower() == "retry-after":
                raw_value = value
                break
    if raw_value is None:
        return None
    text = str(raw_value).strip()
    if not text:
        return None
    try:
        numeric = float(text)
    except ValueError:
        try:
            target = parsedate_to_datetime(text)
        except (TypeError, ValueError, IndexError):
            return None
        if target.tzinfo is None:
            target = target.replace(tzinfo=timezone.utc)
        delta = (target - datetime.now(timezone.utc)).total_seconds()
        if not math.isfinite(delta):
            return None
        return max(1.0, min(120.0, round(delta, 2)))
    if not math.isfinite(numeric):
        return None
    return max(1.0, min(120.0, numeric))


def _argon_hash(email: str, password: str, size: int, domain: str) -> str:
    try:
        import argon2.low_level
    except ImportError:
        raise ProviderError(
            "novelai",
            "argon2-cffi is required for username/password auth. Install with: pip install argon2-cffi",
        )
    pre_salt = f"{password[:6]}{email}{domain}"
    blake = blake2b(digest_size=16)
    blake.update(pre_salt.encode())
    salt = blake.digest()
    raw = argon2.low_level.hash_secret_raw(
        password.encode(),
        salt,
        time_cost=2,
        memory_cost=int(2000000 / 1024),
        parallelism=1,
        hash_len=size,
        type=argon2.low_level.Type.ID,
    )
    return base64.urlsafe_b64encode(raw).decode()


def _get_access_key(email: str, password: str) -> str:
    return _argon_hash(email, password, 64, "novelai_data_access_key")[:64]


class _NovelAITransportProvider:
    name = "novelai"

    def __init__(self, config: ProviderConfig) -> None:
        self._config = config
        self._access_token = ""
        self._client: Any = None
        settings = self._config.settings
        self._base_url: str = settings.get("base_url", BASE_URL)
        self._timeout: int = settings.get("timeout", 120)
        self._retry: int = settings.get("retry", 3)
        self._retry_interval: float | None = settings.get("retry_interval")
        self._transport_mode: str = str(
            settings.get("transport") or DEFAULT_NOVELAI_TRANSPORT
        ).strip().lower()
        self._impersonate: str = str(
            settings.get("impersonate") or DEFAULT_NOVELAI_IMPERSONATE
        ).strip()
        self._active_transport: str = "httpx"
        # header_profile: "auto"（默认：官网用全套浏览器头，第三方中转用纯净接口头避免跨域白名单拒绝）、
        # "official"（强制官网浏览器头）、"relay"（强制纯净中转头）
        self._header_profile: str = str(settings.get("header_profile") or "auto").strip().lower()
        self._use_relay_headers: bool = self._resolve_use_relay_headers()
        base_headers = RELAY_DEFAULT_HEADERS if self._use_relay_headers else BROWSER_HEADERS
        # settings.headers 可以覆盖或追加，Authorization 仍由本类设置
        self._headers: dict[str, str] = {**base_headers, **dict(settings.get("headers") or {})}

    def _resolve_use_relay_headers(self) -> bool:
        if self._header_profile == "relay":
            return True
        if self._header_profile == "official":
            return False
        return is_relay_base_url(self._base_url)

    def _resolve_transport_mode(self) -> str:
        if self._transport_mode == "curl_cffi":
            if curl_requests is not None and CurlMime is not None:
                return "curl_cffi"
            logger.warning("[NovelAI] curl_cffi is unavailable, falling back to httpx")
            return "httpx"
        if self._transport_mode == "httpx":
            return "httpx"
        raise ProviderError(
            self.name,
            f"Unsupported NovelAI transport: {self._transport_mode!r}",
        )

    async def initialize(self) -> None:
        self._active_transport = self._resolve_transport_mode()
        auth = self._config.auth
        access_token = resolve_novelai_access_token(
            auth.get("access_token"),
            client_py_path=auth.get("client_py_path") or auth.get("client_py"),
        )
        if access_token:
            self._access_token = access_token
        elif "access_key" in auth and auth["access_key"]:
            self._access_token = await self._login(auth["access_key"])
        elif "username" in auth and "password" in auth:
            access_key = _get_access_key(auth["username"], auth["password"])
            self._access_token = await self._login(access_key)
        else:
            raise ProviderError(
                self.name,
                "No valid auth config. Provide access_token, NAI_ACCESS_TOKEN, client_py_path, access_key, or username+password.",
            )
        if self._active_transport == "curl_cffi":
            assert curl_requests is not None
            self._client = curl_requests.AsyncSession(
                impersonate=self._impersonate,
                default_headers=False,
                headers=self._headers,
                timeout=self._timeout,
            )
            logger.info(
                "[NovelAI] Initialized raw transport (curl_cffi, impersonate={})",
                self._impersonate,
            )
        else:
            http2_enabled = _has_h2()
            self._client = httpx.AsyncClient(
                timeout=self._timeout,
                headers=self._headers,
                http2=http2_enabled,
            )
            logger.info("[NovelAI] Initialized raw transport (httpx, http2={})", http2_enabled)

    async def close(self) -> None:
        if self._client is not None:
            if hasattr(self._client, "aclose"):
                await self._client.aclose()
            elif hasattr(self._client, "close"):
                res = self._client.close()
                if inspect.isawaitable(res):
                    await res
            self._client = None
        logger.info("[NovelAI] Closed raw transport")

    async def generate_raw(self, payload: NovelAIRawPayload | dict[str, Any]) -> NovelAIRawResult:
        raw_payload = NovelAIRawPayload.model_validate(payload)
        return await self._request(payload=raw_payload)

    async def generate_multipart(
        self,
        payload: NovelAIRawPayload,
        *,
        image_bytes: bytes,
        mask_bytes: bytes,
    ) -> NovelAIRawResult:
        request_json = json.dumps(payload.model_dump()).encode("utf-8")
        files = [
            ("image", ("blob", image_bytes, "image/png")),
            ("mask", ("blob", mask_bytes, "image/png")),
            ("request", ("blob", request_json, "application/json")),
        ]
        return await self._request(payload=payload, files=files)

    async def _request(
        self,
        *,
        payload: NovelAIRawPayload,
        files: list[tuple[str, tuple[str, bytes, str]]] | None = None,
    ) -> NovelAIRawResult:
        assert self._client is not None

        retry_records: list[RetryRecord] = []
        last_error: Exception | None = None

        for attempt in range(1, self._retry + 1):
            try:
                # 官网前端每次尝试带新的 correlation id；第三方中转仅发送干净的鉴权头
                if self._use_relay_headers:
                    headers = {"Authorization": f"Bearer {self._access_token}"}
                else:
                    headers = {**trace_headers(), "Authorization": f"Bearer {self._access_token}"}
                request_kwargs: dict[str, Any] = {
                    "headers": headers,
                    "timeout": self._timeout,
                }
                if files is None:
                    request_kwargs["json"] = payload.model_dump()
                elif self._active_transport == "curl_cffi":
                    request_kwargs["multipart"] = _build_curl_mime(files)
                else:
                    request_kwargs["files"] = files

                mp_handle = request_kwargs.get("multipart")
                try:
                    resp = await self._client.post(
                        f"{self._base_url}/ai/generate-image",
                        **request_kwargs,
                    )
                finally:
                    if mp_handle is not None and hasattr(mp_handle, "close"):
                        mp_handle.close()

                if resp.status_code == 429:
                    wait = self._rate_limit_wait_seconds(attempt, resp.headers)
                    retry_records.append(
                        RetryRecord(
                            attempt=attempt,
                            status_code=resp.status_code,
                            error="Rate limited",
                            retryable=attempt < self._retry,
                            sleep_seconds=wait if attempt < self._retry else None,
                        )
                    )
                    if attempt >= self._retry:
                        raise RateLimitError(self.name, retry_after=wait)
                    logger.warning("[NovelAI] Raw transport rate limited, waiting {}s...", wait)
                    await asyncio.sleep(wait)
                    continue

                if resp.status_code >= 400:
                    retryable = resp.status_code in {500, 502, 503, 504} and attempt < self._retry
                    wait = self._retry_wait_seconds(attempt, default=2.0) if retryable else None
                    detail = f"HTTP {resp.status_code}: {resp.text[:500]}"
                    retry_records.append(
                        RetryRecord(
                            attempt=attempt,
                            status_code=resp.status_code,
                            error=detail,
                            retryable=retryable,
                            sleep_seconds=wait,
                        )
                    )
                    if not retryable:
                        raise ProviderError(self.name, detail)
                    logger.warning(
                        "[NovelAI] Raw transport attempt {}/{} failed: {}",
                        attempt,
                        self._retry,
                        detail,
                    )
                    await asyncio.sleep(wait)
                    continue

                retry_records.append(
                    RetryRecord(
                        attempt=attempt,
                        status_code=resp.status_code,
                        retryable=False,
                    )
                )
                return NovelAIRawResult(
                    images=extract_zip_images(resp.content),
                    request_payload=payload,
                    retry_records=retry_records,
                    response_headers={str(k): str(v) for k, v in resp.headers.items()},
                )
            except (RateLimitError, ProviderError) as exc:
                last_error = exc
                if retry_records and retry_records[-1].attempt == attempt:
                    if not retry_records[-1].retryable:
                        break
                else:
                    retry_records.append(
                        RetryRecord(
                            attempt=attempt,
                            error=str(exc),
                            retryable=False,
                        )
                    )
                    break
            except _TIMEOUT_EXCEPTIONS as exc:
                retryable = attempt < self._retry
                wait = self._retry_wait_seconds(attempt, default=2.0) if retryable else None
                last_error = ProviderError(self.name, f"Timeout: {exc}", exc)
                retry_records.append(
                    RetryRecord(
                        attempt=attempt,
                        error=f"Timeout: {exc}",
                        retryable=retryable,
                        sleep_seconds=wait,
                    )
                )
                if not retryable:
                    break
                logger.warning("[NovelAI] Raw transport timeout on attempt {}/{}", attempt, self._retry)
                if wait is not None:
                    await asyncio.sleep(wait)

        message = str(last_error or ProviderError(self.name, "All retries exhausted"))
        raise ProviderError(self.name, f"{message}; retry_records={retry_records!r}")

    def _rate_limit_wait_seconds(self, attempt: int, headers: Any) -> float:
        hint = _parse_retry_after_seconds(headers)
        if hint is not None:
            return hint
        if self._retry_interval is not None:
            base = max(0.0, float(self._retry_interval))
            if base == 0.0:
                return 0.0
            backoff = min(60.0, base * (2 ** (attempt - 1)))
        else:
            backoff = min(60.0, float(5 * (2 ** (attempt - 1))))
        return round(backoff + random.uniform(0.5, 2.5), 2)

    def _retry_wait_seconds(self, attempt: int, *, default: float) -> float:
        if self._retry_interval is None:
            return default
        return max(0.0, float(self._retry_interval))

    async def _login(self, access_key: str) -> str:
        mode = self._resolve_transport_mode()
        if mode == "curl_cffi":
            assert curl_requests is not None
            async with curl_requests.AsyncSession(
                impersonate=self._impersonate,
                default_headers=False,
                headers=self._headers,
                timeout=30,
            ) as client:
                resp = await client.post(
                    f"{AUTH_URL}/user/login",
                    json={"key": access_key},
                    headers=trace_headers(),
                )
        else:
            async with httpx.AsyncClient(
                timeout=30,
                headers=self._headers,
                http2=_has_h2(),
            ) as client:
                resp = await client.post(
                    f"{AUTH_URL}/user/login",
                    json={"key": access_key},
                    headers=trace_headers(),
                )
        if resp.status_code != 200:
            raise ProviderError(self.name, f"Login failed: {resp.status_code} {resp.text}")
        return resp.json()["accessToken"]


class NovelAIRawClient:
    def __init__(self, config: ProviderConfig) -> None:
        self._config = config
        self._provider = _NovelAITransportProvider(config)

    async def initialize(self) -> None:
        await self._provider.initialize()

    async def close(self) -> None:
        await self._provider.close()

    async def generate_raw(self, payload: NovelAIRawPayload) -> NovelAIRawResult:
        return await self._provider.generate_raw(payload)

    async def generate_multipart(
        self,
        payload: NovelAIRawPayload,
        *,
        image_bytes: bytes,
        mask_bytes: bytes,
    ) -> NovelAIRawResult:
        return await self._provider.generate_multipart(
            payload,
            image_bytes=image_bytes,
            mask_bytes=mask_bytes,
        )
