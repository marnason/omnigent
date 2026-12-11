"""A rate-limited ``gh`` answer holds that host's reads, and says so, only with the flag on."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor

import pytest

from omnigent.runner import github_rate_limit, github_resource, pr_resource
from omnigent.runner.github_rate_limit import RateLimit
from omnigent.runner.pull_request_errors import RateLimitedError
from omnigent.runner.session_prs import PullRequestRef

_HOST = "ghe.example.com"
_PR = PullRequestRef.from_url(f"https://{_HOST}/example/app/pull/7")
_VIEW = ["pr", "view", "7", "-R", f"{_HOST}/example/app", "--json", "title"]
_REST_LIMIT = (1, "", "API rate limit exceeded for user ID 1. (HTTP 403)")
_GRAPHQL_LIMIT = (
    1,
    json.dumps({"data": None, "errors": [{"type": "RATE_LIMITED", "message": "limit"}]}),
    "GraphQL: API rate limit already exceeded for user ID 1.",
)


@pytest.mark.parametrize(
    ("answer", "limit"),
    [
        (_REST_LIMIT, RateLimit("primary")),
        (_GRAPHQL_LIMIT, RateLimit("primary")),
        ((0, _GRAPHQL_LIMIT[1], ""), RateLimit("primary")),
        ((1, "", "You have exceeded a secondary rate limit."), RateLimit("secondary")),
        ((1, "", "HTTP 429: Too Many Requests"), RateLimit("secondary")),
        (
            (75, "", "[command_timer] Rate limit reached for gh auth; retry in 1sec."),
            RateLimit("local", 1.0),
        ),
        ((75, "", "Rate limit reached; retry in 2 min"), RateLimit("local", 120.0)),
        ((75, "", ""), None),
        ((1, "", "HTTP 401: Bad credentials"), None),
        ((1, "", "The client certificate is missing or expired"), None),
        ((0, '{"data": {}}', ""), None),
        ((None, "", "timed out"), None),
    ],
)
def test_classify_names_only_a_rate_limit(
    answer: tuple[int | None, str, str], limit: RateLimit | None
) -> None:
    assert github_rate_limit.classify(*answer) == limit


@pytest.mark.parametrize(
    ("argv", "reads"),
    [
        (_VIEW, True),
        (["pr", "diff", "7"], True),
        (["auth", "status", "--json", "hosts"], True),
        (["auth", "token", "-h", _HOST], False),
        (["repo", "set-default", "--view"], False),
        (["label", "list", "-R", "github.com/o/r", "--json", "name"], True),
        (["label", "create", "bug", "-R", "github.com/o/r"], False),
        (["api", "--hostname", _HOST, "repos/o/r/pulls/7/files"], True),
        (["api", "--hostname", _HOST, "--method", "GET", "repos/o/r/pulls", "-f", "head=x"], True),
        (["api", "--hostname", _HOST, "graphql", "-f", "query=q"], False),
        (["api", "graphql", "-f", "query=query($n: Int!) { viewer { login } }"], True),
        (["api", "graphql", "--raw-field", "query=\n{ viewer { login } }"], True),
        (["api", "graphql", "-f", "query=mutation { addComment { clientMutationId } }"], False),
        (["api", "--hostname", _HOST, "-X", "PATCH", "repos/o/r/pulls/7", "--input", "f"], False),
        (["pr", "merge", "7"], False),
    ],
)
def test_network_read_tells_reads_from_writes_and_local_commands(
    argv: list[str], reads: bool
) -> None:
    assert github_rate_limit.network_read(argv) is reads


def test_a_hold_doubles_per_answer_after_it_ended_up_to_its_cap_and_takes_a_stated_wait() -> None:
    now = [100.0]
    holds = github_rate_limit.Holds(monotonic=lambda: now[0], epoch=lambda: 1_000_000 + now[0])
    waits = []
    for _ in range(6):
        hold = holds.record(_HOST, "graphql", RateLimit("primary"))
        waits.append(hold.until_monotonic - now[0])
        now[0] = hold.until_monotonic
    assert waits == [60.0, 120.0, 240.0, 480.0, 900.0, 900.0]
    assert holds.record(_HOST, "rest", RateLimit("local", 1.0)).until_monotonic == now[0] + 1.0
    assert holds.held(_HOST) is not None
    now[0] += 1.0
    assert holds.held(_HOST) is None
    holds.clear(_HOST, "graphql", now[0])
    assert holds.record(_HOST, "graphql", RateLimit("primary")).strikes == 1


def test_answers_landing_while_a_hold_lasts_keep_it_and_add_no_strike() -> None:
    now = [0.0]
    holds = github_rate_limit.Holds(monotonic=lambda: now[0])
    first = holds.record(_HOST, "graphql", RateLimit("primary"))
    now[0] += 5.0
    for _ in range(4):
        assert holds.record(_HOST, "graphql", RateLimit("primary")) == first
    # A longer stated wait stretches the same hold, still without a strike.
    local = holds.record(_HOST, "rest", RateLimit("local", 10.0))
    longer = holds.record(_HOST, "rest", RateLimit("local", 300.0))
    assert (longer.strikes, longer.since_monotonic) == (1, local.since_monotonic)
    assert longer.until_monotonic == now[0] + 300.0
    assert holds.held(_HOST, "rest") == longer


def test_a_primary_hold_covers_its_budget_and_only_a_later_read_of_it_clears_it() -> None:
    now = [0.0]
    holds = github_rate_limit.Holds(monotonic=lambda: now[0])
    before = holds.now()
    now[0] += 1.0
    holds.record(_HOST, "graphql", RateLimit("primary"))
    assert holds.held(_HOST, "graphql") is not None
    assert holds.held(_HOST, "rest") is None
    # A REST read, or a GraphQL read that started before the hold, proves nothing.
    holds.clear(_HOST, "rest", holds.now())
    holds.clear(_HOST, "graphql", before)
    assert holds.held(_HOST, "graphql") is not None
    holds.clear(_HOST, "graphql", holds.now())
    assert holds.held(_HOST, "graphql") is None
    # A secondary limit holds every read of the host.
    holds.record(_HOST, "graphql", RateLimit("secondary"))
    assert holds.held(_HOST, "rest") is not None


@pytest.mark.parametrize(
    ("argv", "budget"),
    [
        (_VIEW, "graphql"),
        (["pr", "checks", "7"], "graphql"),
        (["repo", "view", "--json", "name"], "graphql"),
        (["api", "--hostname", _HOST, "graphql", "-f", "query=q"], "graphql"),
        (["pr", "diff", "7"], "rest"),
        (["api", "--hostname", _HOST, "repos/o/r/pulls/7/files"], "rest"),
        (["auth", "status", "--json", "hosts"], "rest"),
        (["pr", "merge", "7", "-R", "github.com/o/r", "--squash"], "graphql"),
        (["pr", "edit", "7", "--add-label", "bug"], "graphql"),
        (["label", "list", "-R", "github.com/o/r", "--json", "name"], "graphql"),
        (["label", "list", "-R", "github.com/o/r", "--search=bu"], "rest"),
    ],
)
def test_call_budget_names_the_primary_budget_a_read_spends(argv: list[str], budget: str) -> None:
    assert github_rate_limit.call_budget(argv) == budget


@pytest.fixture
def answers(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[tuple[int | None, str, str]]]:
    """``gh``'s next answers, in turn; each start is counted by :func:`_gh_call_count_scope`."""
    queued: list[tuple[int | None, str, str]] = []
    monkeypatch.setattr(
        github_resource, "_run", lambda _argv, **_: queued.pop(0) if queued else (0, "{}", "")
    )
    yield queued


def _gh(argv: list[str]) -> tuple[int | None, str, str]:
    return github_resource._gh(argv, cwd="/root")


def test_with_the_flag_on_a_rate_limited_host_holds_its_reads_until_one_succeeds(
    answers: list[tuple[int | None, str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [0.0]
    monkeypatch.setattr(
        github_rate_limit, "HOLDS", github_rate_limit.Holds(monotonic=lambda: now[0])
    )
    answers.append(_REST_LIMIT)
    with github_resource._gh_call_count_scope() as calls:
        assert _gh(_VIEW) == _REST_LIMIT
        held = _gh(_VIEW)
        # A local command neither waits nor tells the hold anything.
        _gh(["auth", "token", "-h", _HOST])
        # Writes still run, and keep their own refusal.
        _gh(["api", "--hostname", _HOST, "-X", "PATCH", "repos/o/r/pulls/7", "--input", "f"])
        # Another host's reads run.
        _gh(["pr", "view", "1", "-R", "github.com/o/r"])
    assert held[0] is None and "rate limiting" in held[2]
    assert calls.started == 4
    assert github_rate_limit.HOLDS.held(_HOST) is not None

    now[0] += github_rate_limit.FIRST_HOLD_SECONDS
    with github_resource._gh_call_count_scope() as calls:
        assert _gh(_VIEW)[0] == 0
    assert calls.started == 1
    assert github_rate_limit.HOLDS.held(_HOST) is None


def test_one_burst_of_rate_limited_answers_holds_for_the_first_wait_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Polls in flight together all hear the same limit; that is one hold, not five strikes.
    together = threading.Barrier(5, timeout=10)

    def answer(_argv: list[str], **_: object) -> tuple[int | None, str, str]:
        together.wait()
        return _REST_LIMIT

    monkeypatch.setattr(github_resource, "_run", answer)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(lambda _: _gh(_VIEW), range(5)))
    hold = github_rate_limit.HOLDS.held(_HOST)
    assert hold is not None and hold.strikes == 1
    assert hold.until_monotonic - hold.since_monotonic == github_rate_limit.FIRST_HOLD_SECONDS


def test_a_read_that_started_before_the_hold_or_spends_the_other_budget_keeps_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def in_flight(_argv: list[str], **_: object) -> tuple[int | None, str, str]:
        # A GraphQL read is refused while this REST read and an older GraphQL read run.
        github_rate_limit.HOLDS.record(_HOST, "graphql", RateLimit("primary"))
        return 0, "{}", ""

    monkeypatch.setattr(github_resource, "_run", in_flight)
    assert _gh(["pr", "view", "7", "-R", f"{_HOST}/example/app"])[0] == 0
    assert _gh(["pr", "diff", "7", "-R", f"{_HOST}/example/app"])[0] == 0
    with github_resource._gh_call_count_scope() as calls:
        assert _gh(_VIEW)[0] is None
    assert calls.started == 0


def test_with_the_flag_off_every_read_runs_as_before(
    answers: list[tuple[int | None, str, str]],
) -> None:
    answers.extend([_REST_LIMIT, _REST_LIMIT])
    with (
        pr_resource.github_read_budget_scope(False),
        github_resource._gh_call_count_scope() as calls,
    ):
        assert _gh(_VIEW) == _REST_LIMIT
        assert _gh(_VIEW) == _REST_LIMIT
        assert github_rate_limit.HOLDS.held(_HOST) is None
    assert calls.started == 2
    assert github_rate_limit.HOLDS.held(_HOST) is None


def test_a_graphql_query_sent_with_fields_is_held_and_a_mutation_is_not(
    answers: list[tuple[int | None, str, str]],
) -> None:
    answers.append(_GRAPHQL_LIMIT)
    host = ["--hostname", _HOST]
    write = github_resource._pr_json_write

    def send(query: str) -> tuple[int | None, str, str]:
        return write(
            "/root",
            host=host,
            token=None,
            method="POST",
            endpoint="graphql",
            fields={"query": query},
        )

    with github_resource._gh_call_count_scope() as calls:
        limited = send("query { viewer { login } }")
        held = send("query { viewer { login } }")
        mutation = send("mutation { addComment { clientMutationId } }")
    assert limited == _GRAPHQL_LIMIT
    assert held[0] is None and "rate limiting" in held[2]
    assert mutation == (0, "{}", "")
    assert calls.started == 2


def _accounts(state: str, error: str | None = None) -> str:
    account = {"login": "octo", "active": True, "state": state, "host": _HOST}
    if error is not None:
        account["error"] = error
    return json.dumps({"hosts": {_HOST: [account]}})


def test_the_page_hears_of_the_limit_and_a_rate_limited_sign_in_check_is_no_answer(
    answers: list[tuple[int | None, str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(github_resource.shutil, "which", lambda _: "/bin/gh")
    monkeypatch.setattr(github_resource, "_known_github_host", lambda _host: True)
    monkeypatch.setattr(github_resource._config, "github_account_preference", lambda _k: None)
    clock = [0.0]
    monkeypatch.setattr(github_resource, "_accounts_clock", lambda: clock[0])
    answers.extend([(0, _accounts("success"), ""), _REST_LIMIT])

    first = github_resource._reference_info("/root", _PR)
    assert first["rate_limited"]["host"] == _HOST
    assert first["rate_limited"]["kind"] == "primary"
    assert isinstance(first["rate_limited"]["until"], int)
    assert first["pr"] is None

    # The token check now fails on the limit too: the last good listing stands, as no answer.
    clock[0] += github_resource._ACCOUNTS_FRESH_SECONDS + 1
    github_rate_limit.HOLDS.forget()
    github_rate_limit.HOLDS.record(_HOST, "graphql", RateLimit("primary"))
    answers.append((1, _accounts("error", "API rate limit exceeded for user ID 1."), ""))
    again = github_resource._reference_info("/root", _PR)
    assert [account["state"] for account in again["accounts"]] == ["success"]
    assert "error" not in again["accounts"][0] and "_error" not in again["accounts"][0]
    assert again["accounts_check"] == "failed"
    assert again["rate_limited"]["host"] == _HOST
    # The check's limit holds the REST reads it spends.
    assert github_rate_limit.HOLDS.held(_HOST, "rest") is not None

    with pr_resource.github_read_budget_scope(False):
        off = github_resource._reference_info("/root", _PR)
    assert "rate_limited" not in off


def test_a_token_check_failing_otherwise_is_a_failing_sign_in_whatever_graphql_holds(
    answers: list[tuple[int | None, str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(github_resource.shutil, "which", lambda _: "/bin/gh")
    monkeypatch.setattr(github_resource, "_known_github_host", lambda _host: True)
    monkeypatch.setattr(github_resource._config, "github_account_preference", lambda _k: None)
    github_rate_limit.HOLDS.record(_HOST, "graphql", RateLimit("primary"))
    answers.append((1, _accounts("error", "HTTP 401: Bad credentials"), ""))

    info = github_resource._reference_info("/root", _PR)

    assert [account["state"] for account in info["accounts"]] == ["error"]
    assert "accounts_check" not in info


def test_a_failure_on_one_budget_never_reports_the_other_budgets_hold(
    answers: list[tuple[int | None, str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(github_resource.shutil, "which", lambda _: "/bin/gh")
    monkeypatch.setattr(github_resource, "_known_github_host", lambda _host: True)
    monkeypatch.setattr(github_resource._config, "github_account_preference", lambda _k: None)
    monkeypatch.setattr(github_resource, "_pr_token", lambda *_a: None)
    unauthorized = (1, "", "HTTP 401: Bad credentials")

    # REST is held; the PR's GraphQL read runs and fails on its own, not on the limit.
    github_rate_limit.HOLDS.record(_HOST, "rest", RateLimit("primary"))
    answers.extend([(0, _accounts("success"), ""), unauthorized])
    info = github_resource._reference_info("/root", _PR)
    assert info["pr"] is None
    assert "rate_limited" not in info

    # GraphQL is held; a REST read failing on its own is no rate limit either.
    github_rate_limit.HOLDS.forget()
    github_rate_limit.HOLDS.record(_HOST, "graphql", RateLimit("primary"))
    answers.append(unauthorized)
    with pytest.raises(ValueError) as failed:
        github_resource._pr_changed_files("/root", _PR)
    assert not isinstance(failed.value, RateLimitedError)
    # The REST read GitHub rate limited says so.
    answers.append(_REST_LIMIT)
    with pytest.raises(RateLimitedError):
        github_resource._pr_changed_files("/root", _PR)


def test_the_commit_and_reviewer_lookups_wait_while_graphql_is_held(
    answers: list[tuple[int | None, str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(github_resource, "_known_github_host", lambda _host: True)
    github_rate_limit.HOLDS.record(_HOST, "graphql", RateLimit("primary"))
    pr = {"user": {"login": "octo"}}
    with github_resource._gh_call_count_scope() as calls:
        heads = github_resource._other_pr_heads("/root", _PR, pr, ["a1"])
        with pytest.raises(ValueError, match="reviewers"):
            github_resource._assignable_users("/root", ["--hostname", _HOST], None, _PR)
    assert heads == {}
    assert calls.started == 0


def test_review_conversations_say_the_limit_while_the_host_is_held(
    answers: list[tuple[int | None, str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from omnigent.runner import github_review_threads

    monkeypatch.setattr(github_resource, "_known_github_host", lambda _host: True)
    monkeypatch.setattr(github_resource, "_pr_token", lambda *_a: None)
    answers.append(_GRAPHQL_LIMIT)
    with pytest.raises(RateLimitedError) as refused:
        github_review_threads.read_threads("/root", _PR)
    assert refused.value.reason == "rate_limited"
    assert f"rate limiting the host's login on {_HOST}" in str(refused.value)

    with pr_resource.github_read_budget_scope(False), pytest.raises(ValueError) as off:
        answers.append(_GRAPHQL_LIMIT)
        github_review_threads.read_threads("/root", _PR)
    assert not isinstance(off.value, RateLimitedError)
    assert str(off.value) == "GitHub could not load review conversations."


_MERGE_PR = PullRequestRef.from_url("https://github.com/acme/widgets/pull/17")


def _merge(account: str | None = None) -> None:
    # As the provider runs it: every gh call in the step is for the PR's host.
    with github_resource.gh_target_host_scope(_MERGE_PR.host):
        github_resource._run_pr_merge(
            "/root",
            _MERGE_PR,
            ["--squash"],
            action="merge",
            timed_out="timed out",
            account=account,
        )


def _answer_by_command(
    monkeypatch: pytest.MonkeyPatch, answers: dict[tuple[str, str], tuple[int | None, str, str]]
) -> list[list[str]]:
    """Stub the ``gh`` process: each command's answer, by its first two words."""
    started: list[list[str]] = []

    def run(argv: list[str], **_: object) -> tuple[int | None, str, str]:
        words = argv[1:] if argv[0].endswith("gh") else argv
        started.append(words)
        return answers.get((words[0], words[1]), (0, "{}", ""))

    monkeypatch.setattr(github_resource, "_run", run)
    return started


def test_a_merge_github_rate_limited_holds_graphql_reads_and_leaves_rest_reads_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(github_resource, "_known_github_host", lambda _host: True)
    monkeypatch.setattr(github_resource, "_pr_token", lambda *_a: None)
    monkeypatch.setattr(github_resource._config, "github_account_preference", lambda _k: None)
    _answer_by_command(monkeypatch, {("pr", "merge"): _GRAPHQL_LIMIT})

    with pytest.raises(ValueError):
        _merge()

    assert github_rate_limit.HOLDS.held("github.com", "graphql") is not None
    assert github_rate_limit.HOLDS.held("github.com", "rest") is None


@pytest.mark.parametrize(
    ("held", "active", "account", "refusal"),
    [
        # A REST hold refuses the identity check: the merge waits, as no account mismatch.
        ("rest", "work", "work", "rate limiting the host's login on github.com"),
        # A real other account is still refused, whatever GraphQL holds.
        ("graphql", "work", "personal", "only use its own GitHub account, work"),
        (None, "work", "work", None),
    ],
)
def test_a_sandbox_merge_tells_an_unverifiable_identity_from_another_account(
    monkeypatch: pytest.MonkeyPatch,
    held: str | None,
    active: str,
    account: str,
    refusal: str | None,
) -> None:
    monkeypatch.setenv("IS_SANDBOX", "1")
    monkeypatch.setattr(github_resource, "_known_github_host", lambda _host: True)
    if held is not None:
        github_rate_limit.HOLDS.record("github.com", held, RateLimit("primary"))
    signed_in = {"login": active, "active": True, "state": "success", "host": "github.com"}
    started = _answer_by_command(
        monkeypatch,
        {("auth", "status"): (0, json.dumps({"hosts": {"github.com": [signed_in]}}), "")},
    )

    if refusal is None:
        _merge(account)
        assert ["pr", "merge"] in [argv[:2] for argv in started]
        return
    with pytest.raises(ValueError, match=refusal) as refused:
        _merge(account)
    assert isinstance(refused.value, RateLimitedError) is (held == "rest")
    assert ["pr", "merge"] not in [argv[:2] for argv in started]


@pytest.mark.parametrize("kind", ["secondary", "local"])
def test_the_label_picker_waits_out_a_host_wide_hold_and_loads_after_it(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    now = [0.0]
    monkeypatch.setattr(
        github_rate_limit, "HOLDS", github_rate_limit.Holds(monotonic=lambda: now[0])
    )
    monkeypatch.setattr(github_resource, "_known_github_host", lambda _host: True)
    monkeypatch.setattr(github_resource, "_pr_token", lambda *_a: None)
    labels = json.dumps([{"name": "bug", "color": "d73a4a", "description": ""}])
    started = _answer_by_command(monkeypatch, {("label", "list"): (0, labels, "")})
    limit = RateLimit(kind, 30.0 if kind == "local" else None)
    github_rate_limit.HOLDS.record("github.com", "graphql", limit)

    with pytest.raises(ValueError, match="labels"):
        github_resource._repo_labels("/root", _MERGE_PR)
    with pytest.raises(ValueError, match="labels"):
        github_resource._repo_labels("/root", _MERGE_PR, text="bu")
    assert started == []

    with pr_resource.github_read_budget_scope(False):
        assert [
            label["name"] for label in github_resource._repo_labels("/root", _MERGE_PR)["data"]
        ] == ["bug"]
    now[0] += github_rate_limit.MAX_HOLD_SECONDS
    assert [
        label["name"] for label in github_resource._repo_labels("/root", _MERGE_PR)["data"]
    ] == ["bug"]
    assert len(started) == 2
