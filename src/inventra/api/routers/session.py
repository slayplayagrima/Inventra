"""Web sign-in: exchange the API key once for an HttpOnly session cookie and a CSRF token."""

from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException, Request, Response, status

from inventra.api.deps import SessionsDep, SettingsDep, key_matches
from inventra.api.schemas import SessionOut, SignInIn
from inventra.api.websession import COOKIE_NAME, CSRF_HEADER, WebSession, csrf_ok

router = APIRouter(prefix="/api/v1/session", tags=["session"])


def _out(session: WebSession) -> SessionOut:
    return SessionOut(
        csrf_token=session.csrf_token,
        expires_at=datetime.fromtimestamp(session.expires_at, UTC),
    )


@router.post("")
def sign_in(
    body: SignInIn, response: Response, settings: SettingsDep, sessions: SessionsDep
) -> SessionOut:
    """Check the API key and set the session cookie (HttpOnly, SameSite=Strict). Wrong keys are
    throttled: after 10 in 15 minutes, sign-in answers 429 until the window has passed."""
    if settings.api_key is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "API key is not configured")
    wait = sessions.throttled()
    if wait > 0:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "too many wrong keys; try again later",
            headers={"Retry-After": str(int(wait) + 1)},
        )
    if not key_matches(settings, body.api_key):
        sessions.record_failure()
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "wrong API key")
    session = sessions.create()
    response.set_cookie(
        COOKIE_NAME,
        session.token,
        max_age=int(sessions.ttl_seconds),
        path="/",
        secure=settings.cookie_secure,
        httponly=True,
        samesite="strict",
    )
    response.headers["Cache-Control"] = "no-store"
    return _out(session)


@router.get("")
def current_session(request: Request, response: Response, sessions: SessionsDep) -> SessionOut:
    """The signed-in session's CSRF token and expiry, or 401."""
    session = sessions.get(request.cookies.get(COOKIE_NAME))
    if session is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "not signed in")
    response.headers["Cache-Control"] = "no-store"
    return _out(session)


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
def sign_out(
    request: Request, response: Response, settings: SettingsDep, sessions: SessionsDep
) -> None:
    """End the session (needs the CSRF token) and clear the cookie."""
    token = request.cookies.get(COOKIE_NAME)
    session = sessions.get(token)
    if session is not None and not csrf_ok(session, request.headers.get(CSRF_HEADER)):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "missing or invalid CSRF token")
    sessions.revoke(token)
    response.delete_cookie(
        COOKIE_NAME, path="/", secure=settings.cookie_secure, httponly=True, samesite="strict"
    )
