// While GitHub rate limits the host, the page keeps its PR, says why, and its polls wait.

import { afterEach, describe, expect, it, vi } from "vitest";
import type * as CapabilitiesModule from "@/lib/capabilities";
import { githubRecovery, githubRecoveryCopy } from "@/lib/codeHostRecovery";
import { activeRateLimit, rateLimitedPollInterval } from "@/lib/githubRateLimit";
import { lostLoadedPullRequest, lostPullRequestReason } from "@/lib/pullRequestRefreshFailure";
import {
  normalizePullRequestInfo,
  type PullRequestInfo,
} from "@/newPullRequestPage/hooks/usePullRequests";

// The `github_read_budget` flag, read at each use; on by default, as on the server.
const budget = vi.hoisted(() => ({ on: true }));
vi.mock("@/lib/capabilities", async (importOriginal) => ({
  ...(await importOriginal<typeof CapabilitiesModule>()),
  githubReadBudgetEnabled: () => budget.on,
}));

const NOW = Date.UTC(2026, 11, 11, 12, 0, 0);
const PR = "https://ghe.example.com/acme/app/pull/7";
const LIMIT = { host: "ghe.example.com", until: NOW / 1000 + 600, kind: "primary" as const };

function info(overrides: Partial<PullRequestInfo> = {}) {
  return normalizePullRequestInfo({
    object: "session.github.info",
    available: true,
    provider: "github",
    gh_available: true,
    authenticated: true,
    accounts: [{ login: "octocat", host: "ghe.example.com", active: true, state: "success" }],
    repo: { name_with_owner: "acme/app" },
    selected_pr_url: PR,
    pr: { number: 7, url: PR, title: "Add offline PRs", state: "OPEN" },
    ...overrides,
  } as PullRequestInfo);
}

// The host's answer while held: no PR, and its token check failing as a rate limit does.
const HELD = info({
  authenticated: false,
  pr: null,
  accounts: [{ login: "octocat", host: "ghe.example.com", active: true, state: "error" }],
  rate_limited: LIMIT,
});

afterEach(() => {
  budget.on = true;
  vi.useRealTimers();
});

describe("a rate-limited read", () => {
  it("keeps the shown PR and says GitHub is rate limiting, not that the sign-in failed", () => {
    vi.useFakeTimers({ now: NOW });
    expect(lostLoadedPullRequest(info(), HELD)).toBe(true);
    expect(lostPullRequestReason(HELD)).toMatch(
      /^GitHub is rate limiting the session’s host on ghe\.example\.com\. Reads resume around /,
    );
  });

  it("explains itself where no PR was shown yet", () => {
    vi.useFakeTimers({ now: NOW });
    const recovery = githubRecovery(HELD);
    expect(recovery?.kind).toBe("rate-limited");
    expect(githubRecoveryCopy(recovery!).title).toBe("GitHub is rate limiting the session’s host");
  });

  it("holds the next poll until the limit lifts, and no longer", () => {
    expect(rateLimitedPollInterval(HELD, 30_000, NOW)).toBe(600_000);
    expect(rateLimitedPollInterval(HELD, false, NOW)).toBe(false);
    expect(rateLimitedPollInterval(HELD, 30_000, NOW + 601_000)).toBe(30_000);
    expect(rateLimitedPollInterval(info(), 30_000, NOW)).toBe(30_000);
  });

  it("reads as before with the flag off", () => {
    vi.useFakeTimers({ now: NOW });
    budget.on = false;
    expect(activeRateLimit(HELD, NOW)).toBeNull();
    expect(rateLimitedPollInterval(HELD, 30_000, NOW)).toBe(30_000);
    // As today: every account failing gh's check reads as a sign-out, which replaces the PR.
    expect(lostLoadedPullRequest(info(), HELD)).toBe(false);
    expect(githubRecovery(HELD)?.kind).toBe("sign-in-not-working");
  });
});
