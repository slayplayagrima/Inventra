import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { PlanLine } from "../api";
import { App } from "../App";
import { QuantityChart } from "../charts/QuantityChart";
import { SalesChart } from "../charts/SalesChart";
import { ticks } from "../charts/scale";
import { cell, csv } from "../csv";
import { filterLines } from "../pages/Orders";
import { match } from "../router";
import { fakeApi, SESSION } from "./fakeApi";

function line(over: Partial<PlanLine>): PlanLine {
  return {
    series_id: "d:S1:A", store_id: "S1", item_id: "A", status: "ok", segment: "erratic",
    lead_time_days: 5, review_days: 4, service_level: 0.95, on_hand: 10, on_order: 0,
    stock_source: "stock count", expected_demand_protection_window: 20, safety_stock: 5,
    order_up_to_level: 25, inventory_position: 10, order_quantity: 20, days_of_cover: 3,
    calibration_status: "transferred", calibration_status_on_benchmark: "validated", warnings: [],
    supplier_id: "SUP_A", supplier_sku: null, pack_size: 10, moq: 0, unit_cost: 1.5, currency: "GBP",
    order_value: 30, stock_counted_on: "2011-08-30", on_hand_counted: 10, sold_since_count: 0,
    on_order_source: null, quantity_steps: null, uncertainty: "calibrated for W=9", mode: "M1",
    stock_check: "ok", ...over,
  };
}

describe("helpers", () => {
  it("matches routes and decodes parameters", () => {
    expect(match("/plans/:runId/series/:seriesId", "/plans/r1/series/a%3AS1%3AB")).toEqual({ runId: "r1", seriesId: "a:S1:B" });
    expect(match("/plans/:runId", "/plans/r1/series/x")).toBeNull();
    expect(match("/runs", "/run")).toBeNull();
  });

  it("quotes CSV cells only when needed", () => {
    expect(cell("UK_ONLINE")).toBe("UK_ONLINE");
    expect(cell('a "b", c')).toBe('"a ""b"", c"');
    expect(cell(" padded")).toBe('" padded"');
    expect(csv(["a", "b"], [[1, "x\ny"]])).toBe('a,b\n1,"x\ny"\n');
  });

  it("makes round axis ticks that cover the maximum", () => {
    expect(ticks(1370)).toEqual([0, 500, 1000, 1500]);
    expect(ticks(0)).toEqual([0, 1]);
    const t = ticks(7.3);
    expect(t[t.length - 1]).toBeGreaterThanOrEqual(7.3);
  });

  it("filters order lines by status, supplier, mode and text", () => {
    const lines = [
      line({ item_id: "A" }),
      line({ item_id: "B", status: "count this item", order_quantity: 0, stock_check: "count_mismatch" }),
      line({ item_id: "C", status: "lead time beyond calibration", order_quantity: null, mode: null, supplier_id: "SUP_B" }),
      line({ item_id: "D", order_quantity: 0 }),
    ];
    const ids = (ls: PlanLine[]) => ls.map((l) => l.item_id);
    expect(ids(filterLines(lines, "order", "", "", ""))).toEqual(["A"]);
    expect(ids(filterLines(lines, "count", "", "", ""))).toEqual(["B"]);
    expect(ids(filterLines(lines, "skipped", "", "", ""))).toEqual(["C"]);
    expect(ids(filterLines(lines, "all", "SUP_B", "", ""))).toEqual(["C"]);
    expect(ids(filterLines(lines, "all", "", "M1", "d"))).toEqual(["D"]);
  });
});

describe("charts", () => {
  it("draws sales bars, the forecast, closed days and only real gaps as missing", () => {
    const history = [
      { day: "2011-08-26", units: 4, day_status: "observed" }, // Friday
      { day: "2011-08-27", units: null, day_status: "closed" }, // Saturday
      { day: "2011-08-28", units: null, day_status: "store_gap" },
      { day: "2011-08-29", units: 0, day_status: "observed" },
    ];
    const forecast = [
      { day: "2011-08-30", forecast_mean: 3 },
      { day: "2011-08-31", forecast_mean: 2.5 },
    ];
    const { container } = render(<SalesChart history={history} forecast={forecast} closedWeekdays={["SAT"]} unit="piece" />);
    expect(container.querySelectorAll("rect.bar")).toHaveLength(2);
    expect(container.querySelectorAll("rect.closed")).toHaveLength(1);
    expect(container.querySelectorAll("text.missing")).toHaveLength(1);
    expect(container.querySelectorAll("circle.forecast-dot")).toHaveLength(2);
    expect(container.querySelector("desc")?.textContent).toBe(
      "Recorded sales of the last 4 days: 4 piece, 1 missing days. Forecast for the next 2 days: 5.5 piece.",
    );
  });

  it("builds the quantity from demand, safety stock and the stock position", () => {
    const { container } = render(<QuantityChart demand={60} safety={20} position={30} order={50} unit="piece" />);
    const width = (cls: string) => Number(container.querySelector(`rect.${cls}`)?.getAttribute("width"));
    expect(width("seg-demand") / width("seg-safety")).toBeCloseTo(3, 5);
    expect(width("seg-order") / width("seg-stock")).toBeCloseTo(50 / 30, 5);
    expect(container.querySelector("desc")?.textContent).toContain("order-up-to level of 80 piece");
  });
});

describe("orders page", () => {
  it("lists the lines with badges, a summary and the download links", async () => {
    window.history.replaceState(null, "", "/plans/r1");
    fakeApi({
      "GET /api/v1/session": SESSION,
      "GET /api/v1/runs/r1/lines": {
        run_id: "r1", planner: "supply", dataset_id: "d", service_level: 0.95, lead_time_days: null,
        settings: [{ lead_time_days: null, service_level: 0.95 }],
        lines: [
          line({ item_id: "A" }),
          line({ item_id: "B", series_id: "d:S1:B", status: "count this item", order_quantity: 0, stock_check: "count_mismatch", warnings: ["count this item: …"] }),
        ],
      },
    });
    render(<App />);
    expect(await screen.findByRole("link", { name: "A" })).toBeTruthy();
    expect(document.querySelectorAll("td .badge-warn")).toHaveLength(2); // M1 provisional
    expect(screen.getByText("to count first")).toBeTruthy();
    const download = screen.getByRole("link", { name: "Download purchase orders (CSV)" });
    expect(download.getAttribute("href")).toBe("/api/v1/exports/r1/purchase-orders.csv");
    const orders = screen.getByRole("link", { name: "Download order list (CSV)" });
    expect(orders.getAttribute("href")).toBe("/api/v1/exports/r1/orders.csv?service_level=0.95");
  });

  it("shows an empty state when no plan exists", async () => {
    window.history.replaceState(null, "", "/plans");
    fakeApi({ "GET /api/v1/session": SESSION, "GET /api/v1/runs": [] });
    render(<App />);
    expect(await screen.findByText("No plan yet")).toBeTruthy();
  });
});
