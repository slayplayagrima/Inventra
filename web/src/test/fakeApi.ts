import { vi } from "vitest";

export interface Call {
  method: string;
  url: string;
  headers: Record<string, string>;
  body: unknown;
}

/** `{ status, body }` is an answer; anything else is a 200 body. */
function isAnswer(value: unknown): value is { status: number; body?: unknown } {
  return !!value && typeof value === "object" && !Array.isArray(value) && "status" in value && typeof (value as { status: unknown }).status === "number";
}

type Handler = (call: Call) => { status?: number; body?: unknown } | undefined;

/** Replace fetch with handlers keyed by "METHOD /path" (query ignored); records every call. */
export function fakeApi(routes: Record<string, Handler | unknown>) {
  const calls: Call[] = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    const method = init?.method ?? "GET";
    const call: Call = {
      method,
      url,
      headers: (init?.headers as Record<string, string>) ?? {},
      body: init?.body,
    };
    calls.push(call);
    const path = url.split("?")[0] as string;
    const route = routes[`${method} ${path}`];
    const answer =
      typeof route === "function"
        ? (route as Handler)(call)
        : route === undefined
          ? undefined
          : isAnswer(route)
            ? route
            : { body: route };
    if (!answer) return new Response(JSON.stringify({ detail: "Not Found" }), { status: 404 });
    const status = answer.status ?? 200;
    return new Response(status === 204 ? null : JSON.stringify(answer.body ?? null), { status });
  });
  vi.stubGlobal("fetch", fetchMock);
  return calls;
}

export const SESSION = { signed_in: true, csrf_token: "csrf-1", expires_at: "2026-12-28T00:00:00Z" };
