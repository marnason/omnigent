"""Tell a rate-limited ``gh`` answer apart from a sign-in failure, and hold a host's reads.

GitHub refuses a rate-limited call with a 403 or 429 and "API rate limit exceeded", or a
GraphQL ``RATE_LIMITED`` error; a rate-limiting ``gh`` wrapper on the host exits with
``EX_TEMPFAIL`` (75). Each answer holds that host's reads until it is likely to be lifted,
so polls stop spending a budget that is already spent. A held host is cleared by the
first call that succeeds there.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

RateLimitKind = Literal["primary", "secondary", "local"]

# sysexits' "temporary failure, try again": how a rate-limiting gh wrapper refuses a call.
EX_TEMPFAIL = 75
# With no reset time in gh's answer, a hold lasts this long, doubling per answer up to the cap.
FIRST_HOLD_SECONDS = 60.0
MAX_HOLD_SECONDS = 900.0

_PRIMARY = re.compile(r"API rate limit (?:already )?exceeded", re.I)
_SECONDARY = re.compile(r"secondary rate limit|\bHTTP 429\b|abuse detection", re.I)
_LOCAL = re.compile(r"rate limit reached", re.I)
_RETRY_IN = re.compile(r"retry in (\d+)\s*(s|sec|secs|seconds|m|min|mins|minutes)\b", re.I)


# ``gh`` commands that read GitHub over the network; local ones such as ``auth token`` never wait.
_NETWORK_READS = frozenset(
    {
        ("pr", "view"),
        ("pr", "diff"),
        ("pr", "list"),
        ("pr", "checks"),
        ("repo", "view"),
        ("auth", "status"),
    }
)
_SENDS_FIELDS = frozenset({"-f", "--raw-field", "-F", "--field", "--input"})


def network_read(argv: Sequence[str]) -> bool:
    """Whether ``gh`` *argv* only reads GitHub: a ``pr view``-style read or a ``gh api`` GET.

    ``gh api`` sends a GET unless ``-X``/``--method`` names another method or it sends
    fields; a GraphQL query sent as a POST says so itself (see ``_gh``'s ``read``).
    """
    words = list(argv)
    if tuple(words[:2]) in _NETWORK_READS:
        return True
    if not words or words[0] != "api":
        return False
    for flag in ("-X", "--method"):
        if flag in words[:-1]:
            return words[words.index(flag) + 1].upper() == "GET"
    return not _SENDS_FIELDS.intersection(words)


def call_host(argv: Sequence[str]) -> str | None:
    """The host ``gh`` *argv* names: ``--hostname``, ``-h``, or ``-R host/owner/repo``."""
    words = list(argv)
    for flag in ("--hostname", "-h"):
        if flag in words[:-1]:
            return words[words.index(flag) + 1].lower()
    if "-R" in words[:-1]:
        parts = words[words.index("-R") + 1].split("/")
        if len(parts) == 3:
            return parts[0].lower()
    return None


@dataclass(frozen=True)
class RateLimit:
    """What a rate-limited answer said: which limit, and when to ask again if it said."""

    kind: RateLimitKind
    retry_after_s: float | None = None


def classify(returncode: int | None, stdout: str, stderr: str) -> RateLimit | None:
    """The rate limit a finished ``gh`` call ran into, or ``None`` when it didn't.

    :param returncode: ``gh``'s exit code; ``None`` when it never ran.
    :param stdout: What it printed, which for ``gh api`` is GitHub's own answer.
    :param stderr: Its error output.
    """
    if returncode is None:
        return None
    if returncode == EX_TEMPFAIL and _LOCAL.search(stderr):
        return RateLimit("local", _retry_in(stderr))
    if returncode != 0 and _PRIMARY.search(stderr):
        return RateLimit("primary")
    if returncode != 0 and _SECONDARY.search(stderr):
        return RateLimit("secondary")
    if _graphql_rate_limited(stdout):
        return RateLimit("primary")
    return None


def _retry_in(stderr: str) -> float | None:
    match = _RETRY_IN.search(stderr)
    if match is None:
        return None
    seconds = float(match[1])
    return seconds * 60 if match[2].lower().startswith("m") else seconds


def _graphql_rate_limited(stdout: str) -> bool:
    if '"RATE_LIMITED"' not in stdout:
        return False
    try:
        errors = json.loads(stdout).get("errors")
    except (ValueError, AttributeError):
        return False
    return isinstance(errors, list) and any(
        isinstance(error, dict) and error.get("type") == "RATE_LIMITED" for error in errors
    )


@dataclass(frozen=True)
class Hold:
    """A host whose reads wait: until when, on which limit, after how many answers in a row."""

    host: str
    until_monotonic: float
    until_epoch: float
    kind: RateLimitKind
    strikes: int

    def payload(self) -> dict[str, object]:
        """The ``rate_limited`` object an info payload carries, e.g. for the page's notice."""
        return {"host": self.host, "until": round(self.until_epoch), "kind": self.kind}


class Holds:
    """Every host's hold in this process."""

    def __init__(
        self,
        monotonic: Callable[[], float] = time.monotonic,
        epoch: Callable[[], float] = time.time,
    ) -> None:
        self._lock = threading.Lock()
        self._holds: dict[str, Hold] = {}
        self._monotonic = monotonic
        self._epoch = epoch

    def held(self, host: str) -> Hold | None:
        """The host's hold while it lasts, else ``None``."""
        with self._lock:
            hold = self._holds.get(host)
        if hold is None or self._monotonic() >= hold.until_monotonic:
            return None
        return hold

    def record(self, host: str, limit: RateLimit) -> Hold:
        """Hold *host* after a rate-limited answer: as long as it said, else a doubling wait."""
        with self._lock:
            previous = self._holds.get(host)
            strikes = previous.strikes + 1 if previous is not None else 1
            seconds = limit.retry_after_s
            if seconds is None:
                seconds = min(FIRST_HOLD_SECONDS * 2 ** (strikes - 1), MAX_HOLD_SECONDS)
            hold = Hold(
                host=host,
                until_monotonic=self._monotonic() + seconds,
                until_epoch=self._epoch() + seconds,
                kind=limit.kind,
                strikes=strikes,
            )
            self._holds[host] = hold
            return hold

    def clear(self, host: str) -> None:
        """Forget *host*'s hold after a call there succeeded."""
        with self._lock:
            self._holds.pop(host, None)

    def forget(self) -> None:
        """Drop every hold; for tests."""
        with self._lock:
            self._holds.clear()


HOLDS = Holds()
