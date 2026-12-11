"""HTTP client for the Forge Neo REST API.

Every call returns an explicit outcome instead of raising, because a bridge is
expected to survive a Forge instance that is booting, busy, or missing a route.
The instance probed during development had /sdapi/v1/cmd-flags returning 500
while every other route worked, so "route exists" and "route works" are treated
as different questions.
"""

from __future__ import annotations

import ipaddress
import logging
import socket
from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import urlsplit

import httpx

from .config import Config

log = logging.getLogger(__name__)

#: Connect budget per address while finding out which address family answers.
#: A live Forge on the LAN accepts in milliseconds; a dead address would hang
#: for the operating system's own connect timeout, about 21 s on Windows.
PROBE_TIMEOUT = 1.5

Resolver = Callable[..., list]
Connector = Callable[[int, tuple, float], bool]


def _can_connect(family: int, sockaddr: tuple, timeout: float) -> bool:
    try:
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout)
            sock.connect(sockaddr)
        return True
    except OSError:
        return False


def pick_local_address(
    url: str,
    timeout: float = PROBE_TIMEOUT,
    resolver: Resolver = socket.getaddrinfo,
    connector: Connector = _can_connect,
) -> str | None:
    """The local address to pin, or None; see `probe_local_address`."""
    return probe_local_address(url, timeout, resolver, connector)[1]


def probe_local_address(
    url: str,
    timeout: float = PROBE_TIMEOUT,
    resolver: Resolver = socket.getaddrinfo,
    connector: Connector = _can_connect,
) -> tuple[bool, str | None]:
    """Pin the address family when the first one the host resolves to is dead.

    A machine reached by name on a home network (mDNS `host.local`, NetBIOS)
    often resolves to an IPv6 link-local address first and to its IPv4 address
    second, while Forge's `--listen` only binds IPv4 and the firewall drops the
    IPv6 attempt instead of refusing it. Every new connection then waits for the
    operating system's connect timeout before falling back: measured at 21 s per
    request on Windows, against 0.1 s by IP. httpx has no Happy Eyeballs, so the
    bridge checks once which address answers.

    Returns (settled, local_address). local_address is "0.0.0.0" or "::" (it
    restricts httpx to that family while keeping the host name, so TLS and the
    Host header are untouched), or None to keep the default behaviour. settled
    is False when the answer may change on a later try: the name did not
    resolve (mDNS answers intermittently) or no address answered (Forge is
    down, and the request should report that itself).
    """
    parts = urlsplit(url)
    host = parts.hostname
    if not host:
        return True, None
    try:
        ipaddress.ip_address(host)
        return True, None
    except ValueError:
        pass
    try:
        port = parts.port or (443 if parts.scheme == "https" else 80)
        infos = resolver(host, port, type=socket.SOCK_STREAM)
    except (OSError, ValueError):
        return False, None

    seen: set[tuple] = set()
    candidates: list[tuple[int, tuple]] = []
    for family, _type, _proto, _canon, sockaddr in infos:
        key = (family, sockaddr[:2])
        if family in (socket.AF_INET, socket.AF_INET6) and key not in seen:
            seen.add(key)
            candidates.append((family, sockaddr))
    if len({family for family, _ in candidates}) < 2:
        return True, None

    first_family = candidates[0][0]
    for family, sockaddr in candidates:
        if connector(family, sockaddr, timeout):
            if family == first_family:
                return True, None
            log.info("Forge at %s: %s did not answer, using %s", host, candidates[0][1][0], sockaddr[0])
            return True, "0.0.0.0" if family == socket.AF_INET else "::"
    return False, None


@dataclass(frozen=True)
class ApiResult:
    ok: bool
    data: Any = None
    error: str | None = None
    # The HTTP status when the server answered, so a caller can tell a route
    # that does not exist (404 "Not Found") from one that refused the request.
    status: int | None = None
    # FastAPI's `detail`, whole: Merge Studio puts the list of accepted
    # fields there, which the 200-character error excerpt would cut off.
    detail: Any = None

    @property
    def value(self) -> Any:
        return self.data if self.ok else None


class ForgeClient:
    """Thin, fault-tolerant wrapper around the Forge REST API."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._client = self._build_client(None)
        # The address family is chosen on the first request, not here: the
        # server builds its client at import time and must start even when
        # Forge is off. A client swapped in from outside (tests) is left alone.
        self._own_client = self._client
        self._family_checked = False

    def _build_client(self, local_address: str | None) -> httpx.Client:
        transport = httpx.HTTPTransport(local_address=local_address) if local_address else None
        return httpx.Client(
            base_url=self._config.url,
            timeout=self._config.timeout,
            auth=self._config.auth,
            follow_redirects=True,
            transport=transport,
        )

    def _ensure_address_family(self) -> None:
        if self._family_checked:
            return
        if self._client is not self._own_client:
            self._family_checked = True
            return
        # An unsettled probe (name not resolved yet, Forge not up yet) is tried
        # again on the next request instead of locking in the default.
        self._family_checked, local_address = probe_local_address(self._config.url)
        if local_address:
            self._client.close()
            self._client = self._own_client = self._build_client(local_address)

    @property
    def config(self) -> Config:
        return self._config

    def close(self) -> None:
        self._client.close()

    def get(self, path: str, timeout: float | None = None) -> ApiResult:
        return self._request("GET", path, timeout=timeout)

    def post(self, path: str, payload: dict[str, Any], timeout: float | None = None) -> ApiResult:
        return self._request("POST", path, json=payload, timeout=timeout)

    def _request(self, method: str, path: str, **kwargs: Any) -> ApiResult:
        timeout = kwargs.pop("timeout", None)
        self._ensure_address_family()
        try:
            response = self._client.request(
                method,
                path,
                timeout=timeout if timeout is not None else self._config.timeout,
                **kwargs,
            )
        except httpx.TimeoutException:
            return ApiResult(False, error=f"timeout calling {path}")
        except httpx.HTTPError as exc:
            return ApiResult(False, error=f"cannot reach {self._config.url}{path}: {exc}")

        if response.status_code >= 400:
            detail = None
            try:
                body = response.json()
                detail = body.get("detail") if isinstance(body, dict) else None
            except ValueError:
                pass
            return ApiResult(
                False,
                error=f"HTTP {response.status_code} on {path}: {response.text[:200]}",
                status=response.status_code,
                detail=detail,
            )

        try:
            return ApiResult(True, data=response.json(), status=response.status_code)
        except ValueError:
            return ApiResult(False, error=f"non-JSON response from {path}", status=response.status_code)

    # -- convenience wrappers -------------------------------------------------

    def options(self) -> ApiResult:
        return self.get("/sdapi/v1/options")

    def set_options(self, values: dict[str, Any]) -> ApiResult:
        return self.post("/sdapi/v1/options", values)

    def checkpoints(self) -> ApiResult:
        return self.get("/sdapi/v1/sd-models")

    def loras(self) -> ApiResult:
        return self.get("/sdapi/v1/loras")

    def modules(self) -> ApiResult:
        return self.get("/sdapi/v1/sd-modules")

    def samplers(self) -> ApiResult:
        return self.get("/sdapi/v1/samplers")

    def schedulers(self) -> ApiResult:
        return self.get("/sdapi/v1/schedulers")

    def progress(self) -> ApiResult:
        return self.get("/sdapi/v1/progress", timeout=15.0)

    def interrupt(self) -> ApiResult:
        return self.post("/sdapi/v1/interrupt", {}, timeout=15.0)

    def skip(self) -> ApiResult:
        return self.post("/sdapi/v1/skip", {}, timeout=15.0)

    def openapi(self) -> ApiResult:
        return self.get("/openapi.json")

    def txt2img(self, payload: dict[str, Any]) -> ApiResult:
        return self.post("/sdapi/v1/txt2img", payload)

    def img2img(self, payload: dict[str, Any]) -> ApiResult:
        return self.post("/sdapi/v1/img2img", payload)
