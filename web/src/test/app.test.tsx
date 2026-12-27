import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { App } from "../App";
import { fakeApi, SESSION } from "./fakeApi";

const EMPTY_HOME = {
  "GET /api/v1/datasets": [],
  "GET /api/v1/runs": [],
  "GET /api/v1/jobs": [],
  "GET /api/v1/catalog/items": [],
  "GET /api/v1/catalog/imports": [],
};

describe("sign-in", () => {
  it("shows the sign-in form, reports a wrong key and signs in", async () => {
    let tries = 0;
    const calls = fakeApi({
      "GET /api/v1/session": { status: 401, body: { detail: "not signed in" } },
      "POST /api/v1/session": () =>
        ++tries === 1 ? { status: 401, body: { detail: "wrong API key" } } : { body: SESSION },
      ...EMPTY_HOME,
    });
    render(<App />);
    const input = await screen.findByLabelText("Access key");
    fireEvent.change(input, { target: { value: "nope" } });
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    expect(await screen.findByText("wrong API key")).toBeTruthy();
    fireEvent.change(input, { target: { value: "right" } });
    fireEvent.click(screen.getByRole("button", { name: "Sign in" }));
    expect(await screen.findByRole("heading", { name: "Overview" })).toBeTruthy();
    expect(await screen.findByText("No sales uploaded yet")).toBeTruthy();
    const signIn = calls.filter((c) => c.method === "POST" && c.url.endsWith("/session"));
    expect(JSON.parse(String(signIn[1]?.body))).toEqual({ api_key: "right" });
  });

  it("sends the CSRF token when signing out", async () => {
    const calls = fakeApi({
      "GET /api/v1/session": SESSION,
      "DELETE /api/v1/session": { status: 204 },
      ...EMPTY_HOME,
    });
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Sign out" }));
    expect(await screen.findByLabelText("Access key")).toBeTruthy();
    const out = calls.find((c) => c.method === "DELETE");
    expect(out?.headers["X-CSRF-Token"]).toBe("csrf-1");
  });

  it("goes back to sign-in when a request answers 401", async () => {
    fakeApi({
      "GET /api/v1/session": SESSION,
      "GET /api/v1/datasets": { status: 401, body: { detail: "missing or invalid API key" } },
      "GET /api/v1/runs": [],
      "GET /api/v1/jobs": [],
      "GET /api/v1/catalog/items": [],
      "GET /api/v1/catalog/imports": [],
    });
    render(<App />);
    expect(await screen.findByLabelText("Access key")).toBeTruthy();
  });
});

describe("states", () => {
  it("shows an error with a retry when the server fails", async () => {
    let fail = true;
    fakeApi({
      "GET /api/v1/session": SESSION,
      "GET /api/v1/datasets": () => (fail ? { status: 500, body: { detail: "internal error" } } : { body: [] }),
      "GET /api/v1/runs": [],
      "GET /api/v1/jobs": [],
      "GET /api/v1/catalog/items": [],
      "GET /api/v1/catalog/imports": [],
    });
    render(<App />);
    expect(await screen.findByRole("alert")).toBeTruthy();
    expect(screen.getByText("internal error")).toBeTruthy();
    fail = false;
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(await screen.findByText("No sales uploaded yet")).toBeTruthy();
  });

  it("shows a not-found page for unknown addresses", async () => {
    window.history.replaceState(null, "", "/nowhere");
    fakeApi({ "GET /api/v1/session": SESSION });
    render(<App />);
    expect(await screen.findByRole("heading", { name: "Page not found" })).toBeTruthy();
  });
});

describe("stock count", () => {
  it("posts one count as a stock-counts file with the CSRF token", async () => {
    window.history.replaceState(null, "", "/stock?item=A1&store=S1");
    const calls = fakeApi({
      "GET /api/v1/session": SESSION,
      "GET /api/v1/catalog/items": [{ item_id: "A1", name: "Tea, green", unit: "piece", status: "active", min_stock: null, max_stock: null }],
      "GET /api/v1/catalog/items/A1": { item_id: "A1", name: "Tea, green", unit: "piece", stock_counts: [] },
      "GET /api/v1/runs": [],
      "POST /api/v1/catalog/stock-counts": { status: 201, body: { import_id: "i1", kind: "stock-counts", report: {} } },
    });
    render(<App />);
    fireEvent.change(await screen.findByLabelText("On hand (piece)"), { target: { value: "12" } });
    fireEvent.change(screen.getByLabelText(/Note/), { target: { value: 'shelf "B", back' } });
    fireEvent.click(screen.getByRole("button", { name: "Save count" }));
    expect(await screen.findByText(/Count saved/)).toBeTruthy();
    const post = calls.find((c) => c.method === "POST");
    expect(post?.headers["X-CSRF-Token"]).toBe("csrf-1");
    const form = post?.body as FormData;
    const text = await (form.get("file") as File).text();
    const [header, row] = text.trim().split("\n");
    expect(header).toBe("store_id,item_id,on_hand,counted_on,note");
    expect(row).toMatch(/^S1,A1,12,\d{4}-\d{2}-\d{2},"shelf ""B"", back"$/);
    expect(form.get("as_of_day")).toMatch(/^\d{4}-\d{2}-\d{2}$/);
  });
});

describe("run page", () => {
  it("says so when another job is running", async () => {
    window.history.replaceState(null, "", "/run");
    fakeApi({
      "GET /api/v1/session": SESSION,
      "GET /api/v1/datasets": [{ id: "d1", origin: "import", source: "client import x.csv", n_series: 6, first_day: "2011-05-03", last_day: "2011-08-30", scope_note: "", loaded_at: "2026-12-27T00:00:00Z" }],
      "GET /api/v1/jobs": [],
      "GET /api/v1/runs": [{ id: "c1", kind: "calibration", status: "succeeded" }],
      "POST /api/v1/jobs/forecast": { status: 409, body: { detail: "another job is running; try again when it has finished" } },
    });
    render(<App />);
    fireEvent.click(await screen.findByRole("button", { name: "Start plan" }));
    expect(await screen.findByText("Another job is running")).toBeTruthy();
  });
});
