"""Cookie sign-in for the web app: sessions, CSRF tokens and a sign-in throttle.

The web app signs in once with the API key (`POST /api/v1/session`). The server then keeps a
random session token in memory and sets it as an HttpOnly, SameSite=Strict cookie; the browser
never sees the API key again. Every request that changes something (POST, PUT, PATCH, DELETE)
made with the cookie must also send the session's CSRF token in `X-CSRF-Token`. The JSON API
keeps accepting `X-API-Key` exactly as before.

Sessions live in this process only, like the job runner: a restart signs everyone out, and
several workers would not share them. Repeated wrong keys are throttled per process.
"""

import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

COOKIE_NAME = "inventra_session"
CSRF_HEADER = "X-CSRF-Token"
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
MAX_FAILURES = 10
FAILURE_WINDOW_SECONDS = 15 * 60
MAX_SESSIONS = 1000


@dataclass(frozen=True)
class WebSession:
    """A signed-in browser."""

    token: str
    csrf_token: str
    expires_at: float


class SessionStore:
    """In-memory sessions with expiry, and a throttle on failed sign-ins (thread-safe)."""

    def __init__(self, ttl_seconds: float, clock: Callable[[], float] = time.time) -> None:
        self.ttl_seconds = ttl_seconds
        self._now = clock
        self._sessions: dict[str, WebSession] = {}
        self._failures: list[float] = []
        self._lock = threading.Lock()

    def create(self) -> WebSession:
        """A new session; the oldest are dropped beyond `MAX_SESSIONS`."""
        now = self._now()
        session = WebSession(
            token=secrets.token_urlsafe(32),
            csrf_token=secrets.token_urlsafe(32),
            expires_at=now + self.ttl_seconds,
        )
        with self._lock:
            self._expire(now)
            while len(self._sessions) >= MAX_SESSIONS:
                oldest = min(self._sessions.values(), key=lambda s: s.expires_at)
                del self._sessions[oldest.token]
            self._sessions[session.token] = session
        return session

    def get(self, token: str | None) -> WebSession | None:
        """The live session for a cookie value, or None."""
        if not token:
            return None
        with self._lock:
            session = self._sessions.get(token)
            if session is None:
                return None
            if session.expires_at <= self._now():
                del self._sessions[token]
                return None
            return session

    def revoke(self, token: str | None) -> None:
        """Sign a session out (unknown tokens are ignored)."""
        if token:
            with self._lock:
                self._sessions.pop(token, None)

    def throttled(self) -> float:
        """Seconds until another sign-in may be tried (0 when allowed)."""
        now = self._now()
        with self._lock:
            self._failures = [t for t in self._failures if t > now - FAILURE_WINDOW_SECONDS]
            if len(self._failures) < MAX_FAILURES:
                return 0.0
            return self._failures[0] + FAILURE_WINDOW_SECONDS - now

    def record_failure(self) -> None:
        """Count a wrong key."""
        with self._lock:
            self._failures.append(self._now())

    def _expire(self, now: float) -> None:
        for token in [t for t, s in self._sessions.items() if s.expires_at <= now]:
            del self._sessions[token]


def csrf_ok(session: WebSession, header: str | None) -> bool:
    """The request carries this session's CSRF token (constant-time compare)."""
    return header is not None and secrets.compare_digest(
        header.encode(), session.csrf_token.encode()
    )
