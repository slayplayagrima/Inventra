"""Web sign-in: the cookie, CSRF on changes, sign-out, the throttle, CSP and the served app."""

from pathlib import Path

from api_support import API_KEY, HEADERS, Api, build_api, make_settings

from inventra.api import websession


def _api(tmp_path: Path, **overrides: object) -> Api:
    return build_api(make_settings(tmp_path, cookie_secure=False, **overrides))


def _sign_in(api: Api) -> str:
    response = api.client.post("/api/v1/session", json={"api_key": API_KEY})
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    return str(response.json()["csrf_token"])


def test_the_cookie_signs_in_and_changes_need_the_csrf_token(tmp_path: Path) -> None:
    api = _api(tmp_path)
    assert api.client.get("/api/v1/session").status_code == 401
    csrf = _sign_in(api)
    cookie = api.client.cookies.get(websession.COOKIE_NAME)
    assert cookie and cookie != API_KEY  # the browser never keeps the key
    assert api.client.get("/api/v1/datasets").status_code == 200
    assert api.client.get("/api/v1/session").json()["csrf_token"] == csrf
    body = {"dataset_id": "missing"}
    assert api.client.post("/api/v1/jobs/validation", json=body).status_code == 403
    wrong = {websession.CSRF_HEADER: "x" + csrf}
    assert api.client.post("/api/v1/jobs/validation", json=body, headers=wrong).status_code == 403
    right = {websession.CSRF_HEADER: csrf}
    assert api.client.post("/api/v1/jobs/validation", json=body, headers=right).status_code == 404
    # sign-out needs the token too, then the cookie stops working
    assert api.client.delete("/api/v1/session").status_code == 403
    assert api.client.delete("/api/v1/session", headers=right).status_code == 204
    api.client.cookies.set(websession.COOKIE_NAME, cookie)
    assert api.client.get("/api/v1/datasets").status_code == 401


def test_the_cookie_is_httponly_strict_and_secure_by_default(tmp_path: Path) -> None:
    api = build_api(make_settings(tmp_path))
    response = api.client.post("/api/v1/session", json={"api_key": API_KEY})
    cookie = response.headers["set-cookie"].lower()
    for part in ("httponly", "samesite=strict", "secure", "path=/", "max-age=43200"):
        assert part in cookie


def test_wrong_keys_are_refused_then_throttled(tmp_path: Path) -> None:
    api = _api(tmp_path)
    for _ in range(websession.MAX_FAILURES):
        assert api.client.post("/api/v1/session", json={"api_key": "wrong"}).status_code == 401
    throttled = api.client.post("/api/v1/session", json={"api_key": API_KEY})
    assert throttled.status_code == 429 and int(throttled.headers["retry-after"]) > 0
    # the API key header still works for scripts
    assert api.client.get("/api/v1/datasets", headers=HEADERS).status_code == 200


def test_sessions_expire() -> None:
    now = [1000.0]
    store = websession.SessionStore(60, clock=lambda: now[0])
    session = store.create()
    assert store.get(session.token) == session
    now[0] += 61
    assert store.get(session.token) is None
    assert store.get(None) is None and store.get("") is None


def test_responses_carry_a_strict_csp_except_the_docs(tmp_path: Path) -> None:
    api = _api(tmp_path)
    csp = api.client.get("/health").headers["content-security-policy"]
    assert "script-src 'self'" in csp and "unsafe-inline" not in csp
    assert "frame-ancestors 'self'" in csp
    assert api.client.get("/health").headers["x-content-type-options"] == "nosniff"
    assert "content-security-policy" not in api.client.get("/docs").headers


def test_the_built_web_app_is_served_with_client_routes(tmp_path: Path) -> None:
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><div id=root></div>")
    (dist / "assets" / "app-1a2b.js").write_text("console.log(1)")
    api = _api(tmp_path, web_dist=dist)
    for path in ("/", "/orders/abc", "/stock"):
        page = api.client.get(path)
        assert page.status_code == 200 and "id=root" in page.text
        assert page.headers["cache-control"] == "no-cache"
    # HEAD works too (curl -I, link checkers), with the same headers and no body
    for path in ("/", "/plans"):
        head = api.client.head(path)
        assert head.status_code == 200 and head.content == b"", path
        assert "default-src 'self'" in head.headers["content-security-policy"]
        assert head.headers["cache-control"] == "no-cache"
    assert api.client.head("/assets/app-1a2b.js").status_code == 200
    asset = api.client.get("/assets/app-1a2b.js")
    assert asset.status_code == 200 and "immutable" in asset.headers["cache-control"]
    assert api.client.get("/api/v1/nope").status_code == 404
    assert api.client.get("/api/v1/nope").json() == {"detail": "Not Found"}
    assert "id=root" in api.client.get("/..%2F..%2Fapi.db").text  # never a file outside dist
    assert api.client.get("/health").json() == {"status": "ok"}
