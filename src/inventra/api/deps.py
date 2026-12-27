"""Shared request dependencies: settings, database sessions, the job runner and auth (API key
or web session cookie with CSRF)."""

import secrets
from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader
from sqlalchemy.orm import Session, sessionmaker

from inventra.api.websession import (
    COOKIE_NAME,
    CSRF_HEADER,
    SAFE_METHODS,
    SessionStore,
    csrf_ok,
)
from inventra.config import Settings
from inventra.services.jobs import JobRunner

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)


def get_settings(request: Request) -> Settings:
    """Settings the app was created with."""
    settings: Settings = request.app.state.settings
    return settings


def get_factory(request: Request) -> sessionmaker[Session]:
    """The app's session factory."""
    factory: sessionmaker[Session] = request.app.state.factory
    return factory


def get_session(
    factory: Annotated[sessionmaker[Session], Depends(get_factory)],
) -> Iterator[Session]:
    """A read session for one request."""
    with factory() as session:
        yield session


def get_runner(request: Request) -> JobRunner:
    """The process-wide job runner."""
    runner: JobRunner = request.app.state.runner
    return runner


def _key_ok(settings: Settings, key: str) -> bool:
    if settings.api_key is None:
        return False
    return secrets.compare_digest(key.encode(), settings.api_key.get_secret_value().encode())


def get_sessions(request: Request) -> SessionStore:
    """The process-wide web sessions."""
    sessions: SessionStore = request.app.state.sessions
    return sessions


def require_api_key(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
    key: Annotated[str | None, Security(API_KEY_HEADER)] = None,
) -> None:
    """Refuse the request unless it is authenticated.

    Either `X-API-Key` matches the configured key (constant-time compare), or the request
    carries a live web session cookie; with the cookie, requests that change something must
    also send the session's CSRF token. With no key configured the API refuses everything, so a
    deployment cannot be left open by forgetting the secret.
    """
    if settings.api_key is None:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "API key is not configured")
    if key is not None:
        if _key_ok(settings, key):
            return
        raise _unauthorized("missing or invalid API key")
    session = get_sessions(request).get(request.cookies.get(COOKIE_NAME))
    if session is None:
        raise _unauthorized("missing or invalid API key")
    if request.method not in SAFE_METHODS and not csrf_ok(
        session, request.headers.get(CSRF_HEADER)
    ):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "missing or invalid CSRF token")


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status.HTTP_401_UNAUTHORIZED, detail, headers={"WWW-Authenticate": "APIKey"}
    )


def key_matches(settings: Settings, key: str) -> bool:
    """Whether a sign-in key is the configured API key."""
    return _key_ok(settings, key)


SessionDep = Annotated[Session, Depends(get_session)]
FactoryDep = Annotated[sessionmaker[Session], Depends(get_factory)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
RunnerDep = Annotated[JobRunner, Depends(get_runner)]
SessionsDep = Annotated[SessionStore, Depends(get_sessions)]
