"""让请求看起来和 novelai.net 官网前端发的一样。

按官网（Chrome 152，Windows）实际抓到的请求整理；
版本号须与 curl_cffi 的默认 Chrome 指纹版本保持一致，升级时连同 sec-ch-ua 一起改。
"""

from __future__ import annotations

import random
import string
from datetime import datetime, timezone
from urllib.parse import urlparse

CHROME_VERSION = "152"

_OFFICIAL_OR_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "novelai.local"})

RELAY_DEFAULT_HEADERS: dict[str, str] = {
    "Accept": "application/zip, application/json",
}


def is_relay_base_url(base_url: str | None) -> bool:
    """判断 base_url 是否为第三方中转站（非 novelai.net 官网且非本地测试回环）。"""
    if not base_url:
        return False
    host = (urlparse(str(base_url).strip()).hostname or "").strip().lower()
    if not host:
        return False
    if host == "novelai.net" or host.endswith(".novelai.net"):
        return False
    if host in _OFFICIAL_OR_LOCAL_HOSTS or host.endswith(".local") or host.endswith(".invalid"):
        return False
    return True

BROWSER_HEADERS: dict[str, str] = {
    "Accept": "*/*",
    "Accept-Language": "zh-CN,zh;q=0.9,en-US;q=0.8,en;q=0.7",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
    "Origin": "https://novelai.net",
    "Referer": "https://novelai.net/",
    "Priority": "u=1, i",
    "Sec-Ch-Ua": f'"Google Chrome";v="{CHROME_VERSION}", "Chromium";v="{CHROME_VERSION}", "Not?A_Brand";v="24"',
    "Sec-Ch-Ua-Mobile": "?0",
    "Sec-Ch-Ua-Platform": '"Windows"',
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-site",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        f"(KHTML, like Gecko) Chrome/{CHROME_VERSION}.0.0.0 Safari/537.36"
    ),
}

_ID_CHARS = string.ascii_letters + string.digits


def trace_headers() -> dict[str, str]:
    """官网前端每发一次请求都带的两个头：6 位随机 ID 和发起时间（UTC，毫秒）。"""
    now = datetime.now(timezone.utc)
    return {
        "x-correlation-id": "".join(random.choices(_ID_CHARS, k=6)),
        "x-initiated-at": now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z",
    }
