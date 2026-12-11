// While GitHub rate limits the session's host, the page says so and its polls wait it out.

import { githubReadBudgetEnabled } from "@/lib/capabilities";
import type {
  PullRequestInfo,
  PullRequestRateLimit,
} from "@/newPullRequestPage/hooks/usePullRequests";

/** The rate limit an info read reports, while it lasts and the flag is on; else null. */
export function activeRateLimit(
  info: Pick<PullRequestInfo, "rate_limited"> | undefined,
  now = Date.now(),
): PullRequestRateLimit | null {
  const limit = info?.rate_limited;
  if (!limit || !Number.isFinite(limit.until) || limit.until * 1000 <= now) return null;
  return githubReadBudgetEnabled() ? limit : null;
}

/** When the host reads again, as the reader's clock shows it, e.g. "14:05". */
export function rateLimitResumesAt(limit: PullRequestRateLimit): string {
  return new Date(limit.until * 1000).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
  });
}

/** The page's sentence for a rate limit; it names no account or command. */
export function rateLimitMessage(limit: PullRequestRateLimit): string {
  return `GitHub is rate limiting the session’s host on ${limit.host}. Reads resume around ${rateLimitResumesAt(limit)}.`;
}

/** A poll's interval, held back until the rate limit lifts; `interval` as is otherwise. */
export function rateLimitedPollInterval(
  info: Pick<PullRequestInfo, "rate_limited"> | undefined,
  interval: number | false,
  now = Date.now(),
): number | false {
  const limit = activeRateLimit(info, now);
  if (!limit || interval === false) return interval;
  return Math.max(interval, limit.until * 1000 - now);
}
