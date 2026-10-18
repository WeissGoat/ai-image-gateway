from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class NovelAIRawPayload(BaseModel):
    input: str
    model: str
    action: str = "generate"
    parameters: dict[str, Any] = Field(default_factory=dict)
    # 官网前端每次出图都带这个开关（写死为 true，与是否在试用无关）
    use_new_shared_trial: bool = True


class RetryRecord(BaseModel):
    attempt: int
    status_code: int | None = None
    error: str | None = None
    retryable: bool = False
    sleep_seconds: float | None = None


class NovelAIRawImage(BaseModel):
    filename: str
    image_bytes: bytes


class NovelAIRawResult(BaseModel):
    images: list[NovelAIRawImage] = Field(default_factory=list)
    request_payload: NovelAIRawPayload
    retry_records: list[RetryRecord] = Field(default_factory=list)
    response_headers: dict[str, str] = Field(default_factory=dict)
