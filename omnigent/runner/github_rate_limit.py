"""Tell a rate-limited ``gh`` answer apart from a sign-in failure, and hold a host's reads.

GitHub refuses a rate-limited call with a 403 or 429 and "API rate limit exceeded", or a
GraphQL ``RATE_LIMITED`` error; a rate-limiting ``gh`` wrapper on the host exits with
``EX_TEMPFAIL`` (75). Each answer holds that host's reads until it is likely to be lifted,
so polls stop spending a budget that is already spent. GitHub's REST and GraphQL primary
budgets are separate, so a primary hold covers one of them; a secondary or local limit
covers the whole host. A hold is cleared by the first read of its budget that started
after it and succeeded.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

RateLimitKind = Literal["primary", "secondary", "local"]
# Which of GitHub's primary budgets a read spends.
Budget = Literal["graphql", "rest"]
# A hold's scope: one primary budget, or every read of the host.
_Scope = Literal["graphql", "rest", "host"]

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
        ("label", "list"),
        ("auth", "status"),
    }
)
_SENDS_FIELDS = frozenset({"-f", "--raw-field", "-F", "--field", "--input"})


def network_read(argv: Sequence[str]) -> bool:
    """Whether ``gh`` *argv* only reads GitHub: a ``pr view``-style read, a ``gh api`` GET, or
    a ``gh api graphql`` query.

    ``gh api`` sends a GET unless ``-X``/``--method`` names another method or it sends
    fields. GraphQL sends a query and a mutation alike as a POST, so its ``query=`` field
    tells them apart; a query sent with ``--input`` says so itself (see ``_graphql_read``).
    """
    words = list(argv)
    if tuple(words[:2]) in _NETWORK_READS:
        return True
    if not words or words[0] != "api":
        return False
    if "graphql" in words[1:]:
        return any(_graphql_query_field(field) for field in _field_values(words))
    for flag in ("-X", "--method"):
        if flag in words[:-1]:
            return words[words.index(flag) + 1].upper() == "GET"
    return not _SENDS_FIELDS.intersection(words)


def call_budget(argv: Sequence[str]) -> Budget:
    """The primary budget ``gh`` *argv* spends, reads and writes alike.

    GraphQL for every ``gh pr`` command but ``pr diff`` (a merge or an edit included),
    ``repo view``, ``label list`` without ``--search`` and ``gh api graphql``; REST for the
    rest, such as ``pr diff``, a label search, ``auth status`` and ``gh api`` REST paths.
    """
    words = list(argv)
    command = tuple(words[:2])
    if words[:1] == ["pr"]:
        return "rest" if command == ("pr", "diff") else "graphql"
    if command == ("repo", "view"):
        return "graphql"
    if command == ("label", "list"):
        searches = any(w == "--search" or w.startswith("--search=") for w in words)
        return "rest" if searches else "graphql"
    if words[:1] == ["api"] and "graphql" in words[1:]:
        return "graphql"
    return "rest"


def _field_values(words: list[str]) -> list[str]:
    return [words[i + 1] for i, word in enumerate(words[:-1]) if word in _SENDS_FIELDS]


def _graphql_query_field(field: str) -> bool:
    """Whether a ``gh api`` field is a GraphQL ``query=`` that reads, not a mutation."""
    name, _, value = field.partition("=")
    return name == "query" and value.lstrip().startswith(("query", "{"))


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


def classify_message(message: str) -> RateLimit | None:
    """The rate limit an error message names, such as a failing account check's, or ``None``."""
    if _PRIMARY.search(message):
        return RateLimit("primary")
    if _SECONDARY.search(message):
        return RateLimit("secondary")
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
    """A host whose reads wait: until when, on which limit, after how many holds in a row."""

    host: str
    since_monotonic: float
    until_monotonic: float
    until_epoch: float
    kind: RateLimitKind
    strikes: int

    def payload(self) -> dict[str, object]:
        """The ``rate_limited`` object an info payload carries, e.g. for the page's notice."""
        return {"host": self.host, "until": round(self.until_epoch), "kind": self.kind}


class Holds:
    """Every host's holds in this process, one per scope."""

    def __init__(
        self,
        monotonic: Callable[[], float] = time.monotonic,
        epoch: Callable[[], float] = time.time,
    ) -> None:
        self._lock = threading.Lock()
        self._holds: dict[tuple[str, _Scope], Hold] = {}
        self._monotonic = monotonic
        self._epoch = epoch

    def now(self) -> float:
        """This table's clock, for when a read starts; see :meth:`clear`."""
        return self._monotonic()

    def held(self, host: str, budget: Budget | None = None) -> Hold | None:
        """The hold *host*'s reads of *budget* wait on, or any of its holds with no budget.

        The one lasting longest when several apply; ``None`` once they have all ended.
        """
        scopes: tuple[_Scope, ...] = (
            ("graphql", "rest", "host") if budget is None else (budget, "host")
        )
        now = self._monotonic()
        with self._lock:
            active = [
                hold
                for scope in scopes
                if (hold := self._holds.get((host, scope))) is not None
                and now < hold.until_monotonic
            ]
        return max(active, key=lambda hold: hold.until_monotonic, default=None)

    def record(self, host: str, budget: Budget, limit: RateLimit) -> Hold:
        """Hold *host* after a rate-limited answer: as long as it said, else a doubling wait.

        Answers that land while the hold lasts, such as calls already in flight when it
        started, keep it: only an answer after it ended counts as another strike.
        """
        scope: _Scope = budget if limit.kind == "primary" else "host"
        key = (host, scope)
        with self._lock:
            now = self._monotonic()
            previous = self._holds.get(key)
            if previous is not None and now < previous.until_monotonic:
                if (
                    limit.retry_after_s is None
                    or now + limit.retry_after_s <= previous.until_monotonic
                ):
                    return previous
                hold = replace(
                    previous,
                    until_monotonic=now + limit.retry_after_s,
                    until_epoch=self._epoch() + limit.retry_after_s,
                    kind=limit.kind,
                )
            else:
                strikes = previous.strikes + 1 if previous is not None else 1
                seconds = limit.retry_after_s
                if seconds is None:
                    seconds = min(FIRST_HOLD_SECONDS * 2 ** (strikes - 1), MAX_HOLD_SECONDS)
                hold = Hold(
                    host=host,
                    since_monotonic=now,
                    until_monotonic=now + seconds,
                    until_epoch=self._epoch() + seconds,
                    kind=limit.kind,
                    strikes=strikes,
                )
            self._holds[key] = hold
            return hold

    def clear(self, host: str, budget: Budget, started_monotonic: float) -> None:
        """Forget *host*'s holds on *budget* after a read of it, started at
        *started_monotonic* (see :meth:`now`), succeeded.

        A read that started before a hold says nothing about it, so that hold stays.
        """
        with self._lock:
            for scope in (budget, "host"):
                hold = self._holds.get((host, scope))
                if hold is not None and started_monotonic >= hold.since_monotonic:
                    del self._holds[(host, scope)]

    def forget(self) -> None:
        """Drop every hold; for tests."""
        with self._lock:
            self._holds.clear()


HOLDS = Holds()
