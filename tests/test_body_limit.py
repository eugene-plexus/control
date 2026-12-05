"""TD-4: app-level request body limits on control (`InferenceBodyLimit`).

Auth and OIDC routes cap request bodies at 64 KiB; every other HTTP route caps
at 16 MiB, including chunked transfers without a `Content-Length` header.
"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from eugene_plexus_control import body_limit

from .conftest import PASSPHRASE


def test_oversized_login_body_returns_413(active_client: TestClient) -> None:
    oversized = json.dumps({"passphrase": "a" * (65 * 1024)}).encode("utf-8")
    response = active_client.post(
        "/v1/auth/login",
        content=oversized,
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 413, response.text
    detail = response.json()["detail"]
    assert detail["status"] == 413
    assert "64 KiB" in detail["detail"]


def test_oversized_chunked_login_body_returns_413(active_client: TestClient) -> None:
    """Chunked transfers with no Content-Length header are still bounded."""

    def chunks() -> object:
        for _ in range(70):
            yield b"a" * 1024

    response = active_client.post(
        "/v1/auth/login",
        content=chunks(),  # type: ignore[arg-type]
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 413, response.text
    assert "64 KiB" in response.json()["detail"]["detail"]


def test_oversized_oidc_token_body_returns_413(active_client: TestClient) -> None:
    oversized = ("grant_type=authorization_code&code=" + "x" * (65 * 1024)).encode("utf-8")
    response = active_client.post(
        "/oidc/token",
        content=oversized,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert response.status_code == 413, response.text
    detail = response.json()["detail"]
    assert detail["status"] == 413
    assert "64 KiB" in detail["detail"]


def test_oversized_general_json_route_returns_413(active_client: TestClient) -> None:
    # Advertised Content-Length above the 16 MiB default cap is refused immediately.
    response = active_client.patch(
        "/v1/config",
        content=b"{}",
        headers={
            "Content-Type": "application/json",
            "Content-Length": str(body_limit.MAX_BODY_BYTES + 1),
        },
    )
    assert response.status_code == 413, response.text
    detail = response.json()["detail"]
    assert detail["status"] == 413
    assert "16 MiB" in detail["detail"]


def test_normal_sized_requests_still_succeed(active_client: TestClient) -> None:
    login = active_client.post("/v1/auth/login", json={"passphrase": PASSPHRASE})
    assert login.status_code == 200, login.text
    saved = active_client.put("/v1/alerting", json={"rules": [], "slos": []})
    assert saved.status_code == 200, saved.text


def test_chunked_general_route_over_default_limit_returns_413() -> None:
    """Streamed general JSON route over the default limit is rejected even
    without Content-Length (verified with a small limit on a fresh ASGI wrap)."""
    from starlette.responses import JSONResponse
    from starlette.types import Receive, Scope, Send

    async def echo(scope: Scope, receive: Receive, send: Send) -> None:
        await JSONResponse({"ok": True})(scope, receive, send)

    wrapped = body_limit.InferenceBodyLimit(echo, driver=True, default_limit=1024)
    client = TestClient(wrapped)

    def chunks() -> object:
        yield b"{" + b" " * 600
        yield b" " * 600 + b"}"

    res = client.patch(
        "/v1/config",
        content=chunks(),  # type: ignore[arg-type]
        headers={"Content-Type": "application/json"},
    )
    assert res.status_code == 413, res.text
    assert "1 KiB" in res.json()["detail"]["detail"]
