"""Probes are open; every /api route needs the API key; errors carry no stack traces."""

from pathlib import Path

import pytest
from api_support import HEADERS, Api, api, build_api, make_settings

__all__ = ["api"]


def test_probes_and_docs_are_open(api: Api) -> None:
    assert api.client.get("/health").json() == {"status": "ok"}
    assert api.client.get("/ready").json() == {"status": "ready"}
    assert api.client.get("/docs").status_code == 200
    schema = api.client.get("/openapi.json").json()
    assert "demo" in schema["info"]["description"].lower()


def test_api_routes_require_the_key(api: Api) -> None:
    assert api.client.get("/api/v1/datasets").status_code == 401
    assert api.client.get("/api/v1/datasets", headers={"X-API-Key": "wrong"}).status_code == 401
    assert api.client.get("/api/v1/datasets", headers=HEADERS).status_code == 200


def test_without_a_configured_key_everything_is_refused(tmp_path: Path) -> None:
    built = build_api(make_settings(tmp_path, api_key=None))
    response = built.client.get("/api/v1/datasets", headers=HEADERS)
    assert response.status_code == 503


def test_unexpected_errors_hide_internals(api: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    import inventra.api.routers.provenance as provenance

    def boom(*_: object, **__: object) -> None:
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(provenance, "select", boom)
    response = api.client.get("/api/v1/datasets", headers=HEADERS)
    assert response.status_code == 500
    assert response.json() == {"detail": "internal error"}
    assert "secret" not in response.text
