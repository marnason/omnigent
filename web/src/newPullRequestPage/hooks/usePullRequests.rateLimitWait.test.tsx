// With a PR shown, a read GitHub rate limited fails and keeps the PR; the panel's poll then
// waits until the limit lifts, and reads once it has.

import { QueryClient, QueryClientProvider, useQuery } from "@tanstack/react-query";
import { act, cleanup, renderHook } from "@testing-library/react";
import { createElement, type ReactNode } from "react";
import { afterEach, expect, it, vi } from "vitest";
import type * as CapabilitiesModule from "@/lib/capabilities";

vi.mock("@/hooks/RunnerHealthProvider", () => ({
  useSessionRunnerOnline: () => true,
  useSessionHostOnline: () => true,
}));
vi.mock("@/store/chatStore", () => ({
  useChatStore: (selector: unknown) =>
    typeof selector === "function"
      ? (selector as (state: { conversationId: null; sessionStatus: "idle" }) => unknown)({
          conversationId: null,
          sessionStatus: "idle",
        })
      : undefined,
}));
// The `github_read_budget` flag, read at each use.
const budget = vi.hoisted(() => ({ on: true }));
vi.mock("@/lib/capabilities", async (importOriginal) => ({
  ...(await importOriginal<typeof CapabilitiesModule>()),
  githubReadBudgetEnabled: () => budget.on,
}));
vi.mock("@/lib/pullRequestRpc", async (importOriginal) =>
  (await import("@/test/pullRequestRpcOverRest")).pullRequestRpcOverRest(await importOriginal()),
);

import { IDLE_POLL_AFTER_MS } from "@/lib/githubPollIdle";
import { resetHostTransportRecovery } from "@/lib/hostTransportRecovery";
import { PullRequestRefreshFailedError } from "@/lib/pullRequestRefreshFailure";
import {
  pullRequestInfoQueryOptions,
  usePullRequestInfo,
  usePullRequestQueryContext,
} from "./usePullRequests";

const NOW = Date.UTC(2026, 11, 11, 12, 0, 0);
const PR = "https://github.com/acme/app/pull/7";
const ACCOUNT = { login: "octocat", host: "github.com", active: true, state: "success" };
const HOLD_MS = 10 * 60_000;

const SHOWN = {
  object: "session.github.info",
  available: true,
  provider: "github",
  gh_available: true,
  authenticated: true,
  accounts: [ACCOUNT],
  repo: { name_with_owner: "acme/app", host: "github.com" },
  selected_pr_url: PR,
  // A session that tracks its PRs polls every 10 s.
  tracking_available: true,
  pr: {
    number: 7,
    title: "Add offline PRs",
    state: "OPEN",
    url: PR,
    is_draft: false,
    author: "octocat",
    base_ref: "main",
    head_ref: "feature",
    head_sha: "a1",
    checks: { passing: 1, failing: 0, pending: 0, total: 1, runs: [] },
  },
};

afterEach(() => {
  cleanup();
  budget.on = true;
  vi.useRealTimers();
  vi.unstubAllGlobals();
  resetHostTransportRecovery();
});

it("waits until the limit lifts after a shown PR's read is rate limited, then reads", async () => {
  vi.useFakeTimers({ now: NOW });
  const readsAt: number[] = [];
  let heldAt: number | null = null;
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => {
      readsAt.push(Date.now());
      if (readsAt.length !== 2) return new Response(JSON.stringify(SHOWN));
      heldAt = Date.now();
      const until = (heldAt + HOLD_MS) / 1000;
      return new Response(
        JSON.stringify({
          ...SHOWN,
          authenticated: false,
          pr: null,
          rate_limited: { host: "github.com", until, kind: "primary" },
        }),
      );
    }),
  );
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const wrapper = ({ children }: { children: ReactNode }) =>
    createElement(QueryClientProvider, { client }, children);
  const { result } = renderHook(() => usePullRequestInfo("session", { poll: true, prUrl: PR }), {
    wrapper,
  });

  // While the limit lasts, the PR stays and the failed refresh says why.
  await act(async () => {
    await vi.advanceTimersByTimeAsync(60_000);
  });
  expect(heldAt).not.toBeNull();
  expect(result.current.data?.pr?.title).toBe("Add offline PRs");
  expect(result.current.error).toBeInstanceOf(PullRequestRefreshFailedError);
  expect((result.current.error as PullRequestRefreshFailedError).rateLimited?.host).toBe(
    "github.com",
  );

  await act(async () => {
    await vi.advanceTimersByTimeAsync(HOLD_MS + 4 * 60_000);
  });
  client.clear();

  expect(heldAt).not.toBeNull();
  const after = readsAt.filter((at) => at > heldAt!);
  expect(after[0]! - heldAt!).toBe(HOLD_MS);
  expect(result.current.data?.pr?.title).toBe("Add offline PRs");
});

it("waits the limit out once, not slowed again, for a list row in an idle window", async () => {
  vi.useFakeTimers({ now: NOW });
  const readsAt: number[] = [];
  let heldAt: number | null = null;
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => {
      readsAt.push(Date.now());
      // Past the idle threshold, so the row's poll already runs slower.
      if (heldAt !== null || Date.now() - NOW < IDLE_POLL_AFTER_MS + 60_000) {
        return new Response(JSON.stringify(SHOWN));
      }
      heldAt = Date.now();
      const until = (heldAt + HOLD_MS) / 1000;
      return new Response(
        JSON.stringify({
          ...SHOWN,
          authenticated: false,
          pr: null,
          rate_limited: { host: "github.com", until, kind: "primary" },
        }),
      );
    }),
  );
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const wrapper = ({ children }: { children: ReactNode }) =>
    createElement(QueryClientProvider, { client }, children);
  // A list row's own read, as the list builds it.
  renderHook(
    () =>
      useQuery(
        pullRequestInfoQueryOptions(usePullRequestQueryContext("session"), {
          poll: "list",
          prUrl: PR,
          idlePaced: true,
        }),
      ),
    { wrapper },
  );

  await act(async () => {
    await vi.advanceTimersByTimeAsync(IDLE_POLL_AFTER_MS + HOLD_MS + 15 * 60_000);
  });
  client.clear();

  expect(heldAt).not.toBeNull();
  const after = readsAt.filter((at) => at > heldAt!);
  expect(after[0]! - heldAt!).toBe(HOLD_MS);
});

it("polls as before with the flag off", async () => {
  budget.on = false;
  vi.useFakeTimers({ now: NOW });
  const readsAt: number[] = [];
  let heldAt: number | null = null;
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => {
      readsAt.push(Date.now());
      if (readsAt.length !== 2) return new Response(JSON.stringify(SHOWN));
      heldAt = Date.now();
      return new Response(
        JSON.stringify({
          ...SHOWN,
          authenticated: false,
          pr: null,
          rate_limited: { host: "github.com", until: (heldAt + HOLD_MS) / 1000, kind: "primary" },
        }),
      );
    }),
  );
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const wrapper = ({ children }: { children: ReactNode }) =>
    createElement(QueryClientProvider, { client }, children);
  renderHook(() => usePullRequestInfo("session", { poll: true, prUrl: PR }), { wrapper });

  await act(async () => {
    await vi.advanceTimersByTimeAsync(HOLD_MS);
  });
  client.clear();

  // The failed read's own backoff paces the next one.
  const after = readsAt.filter((at) => at > heldAt!);
  expect(after[0]! - heldAt!).toBe(60_000);
});
