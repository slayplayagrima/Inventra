import { type ReactNode, useState } from "react";
import { get, type SeriesDetail, type SeriesLine } from "../api";
import { ModeBadge, StockBadge } from "../components/Badges";
import { Field } from "../components/Fields";
import { Page } from "../components/Layout";
import { Async, Empty } from "../components/States";
import { QuantityChart } from "../charts/QuantityChart";
import { SalesChart } from "../charts/SalesChart";
import { money, num, shortId } from "../format";
import { useLoad } from "../hooks";
import { Link } from "../router";

const UNCERTAINTY_KIND: Record<string, string> = {
  anchor: "calibrated for exactly this window",
  interpolated: "interpolated between two calibrated windows",
};

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="kv">
      <dt>{label}</dt>
      <dd>{children}</dd>
    </div>
  );
}

function text(v: unknown): string {
  return v === null || v === undefined || v === "" ? "–" : String(v);
}

function Explanation({ line, unit }: { line: SeriesLine; unit: string }) {
  const b = line.breakdown;
  const supply = line.planner === "supply";
  const steps = b.quantity_steps as
    | { raw: number; after_moq: number; packs: number; order_quantity: number; pack_size?: number }
    | undefined;
  const warnings = (b.warnings as string[] | undefined) ?? [];
  const withheld = line.stock_check === "count_mismatch";
  return (
    <div className="stack">
      {withheld ? (
        <div className="state state-error" role="alert">
          <strong>Count this item before ordering</strong>
          <p>{text(b.stock_check_detail)}</p>
          <p>
            If the stock were right, the order would be {num(Number(b.quantity_if_stock_is_right))} {unit}.{" "}
            <Link to={`/stock?item=${encodeURIComponent(text(b.item_id))}`}>Enter a new count</Link>
          </p>
        </div>
      ) : null}
      <div className="tiles">
        <div className="tile">
          <span className="tile-value">{num(line.order_quantity)}</span>
          <span className="tile-label">order ({unit})</span>
        </div>
        <div className="tile">
          <span className="tile-value">{num(line.expected_demand_protection_window)}</span>
          <span className="tile-label">expected demand over {text(b.protection_window_days ?? line.lead_time_days + line.review_days)} days</span>
        </div>
        <div className="tile">
          <span className="tile-value">{num(line.safety_stock)}</span>
          <span className="tile-label">safety stock</span>
        </div>
        <div className="tile">
          <span className="tile-value">{num(line.inventory_position)}</span>
          <span className="tile-label">stock position</span>
        </div>
      </div>
      <QuantityChart
        demand={line.expected_demand_protection_window}
        safety={line.safety_stock}
        position={line.inventory_position}
        order={withheld ? Number(b.quantity_if_stock_is_right ?? 0) : line.order_quantity}
        unit={unit}
      />
      <div className="grid">
        <div className="card">
          <h3>Why this quantity</h3>
          <dl>
            <Row label="Mode">
              <ModeBadge mode={line.mode} /> {line.mode ? <span className="muted">{text(b.mode_note)}</span> : null}
            </Row>
            <Row label="Window">
              lead time {line.lead_time_days} days + review {line.review_days} days
              {supply ? <span className="muted"> ({text(b.lead_time_source)}; order days {text(b.order_weekdays)})</span> : null}
            </Row>
            <Row label="Order-up-to level">
              {num(line.expected_demand_protection_window)} + {num(line.safety_stock)} = {num(line.order_up_to_level)}
            </Row>
            <Row label="Raw need">
              {num(line.order_up_to_level)} − {num(line.inventory_position)} = {num(line.order_quantity_raw)}
            </Row>
            {steps ? (
              <Row label="Rounding">
                raw {num(steps.raw)} → MOQ {num(steps.after_moq)} → {steps.packs} packs of {num(Number(b.pack_size ?? steps.pack_size ?? 1))} = {num(steps.order_quantity)}
              </Row>
            ) : (
              <Row label="Case pack">{line.case_pack}</Row>
            )}
            {line.mode === "M0" ? (
              <Row label="Your min/max rule">
                min {num(Number(b.min_stock))}, max {num(Number(b.max_stock))}
              </Row>
            ) : null}
            {supply ? <Row label="Order value">{money(line.order_value, b.currency as string | null)}</Row> : null}
          </dl>
        </div>
        <div className="card">
          <h3>Uncertainty</h3>
          <dl>
            <Row label="Segment">{line.segment}</Row>
            <Row label="Service level">{Math.round(line.service_level_bp / 100)}%</Row>
            <Row label="Status on this data">{line.calibration_status}</Row>
            <Row label="Status on the benchmark">{text(b.calibration_status_on_benchmark)}</Row>
            {b.uncertainty ? <Row label="Window used">{text(b.uncertainty)}</Row> : null}
            {b.uncertainty_kind ? (
              <Row label="Kind">{UNCERTAINTY_KIND[String(b.uncertainty_kind)] ?? text(b.uncertainty_kind)}</Row>
            ) : null}
            {b.uncertainty_source ? <Row label="From">{text(b.uncertainty_source)}</Row> : null}
            <Row label="Method">{text(b.safety_stock_method ?? "empirical lead-time errors per segment")}</Row>
          </dl>
        </div>
        <div className="card">
          <h3>Stock</h3>
          <dl>
            <Row label="Source">{text(b.stock_source)}</Row>
            {supply ? (
              <>
                <Row label="Counted">
                  {num(Number(b.on_hand_counted))} on {text(b.stock_counted_on)}
                </Row>
                <Row label="Sold since the count">{num(Number(b.sold_since_count))}</Row>
              </>
            ) : null}
            <Row label="On hand now">{num(Number(b.on_hand))}</Row>
            <Row label="On order">
              {num(Number(b.on_order))} {supply ? <span className="muted">({text(b.on_order_source)})</span> : null}
            </Row>
            <Row label="Check">
              {line.stock_check ? <StockBadge check={line.stock_check} /> : null} {line.stock_check === "ok" || !line.stock_check ? "ok" : ""}
            </Row>
          </dl>
        </div>
      </div>
      {warnings.length > 0 ? (
        <div className="card">
          <h3>Notes on this line</h3>
          <ul>
            {warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </div>
      ) : null}
    </div>
  );
}

function Body({ detail }: { detail: SeriesDetail }) {
  const [index, setIndex] = useState(() => {
    const i = detail.lines.findIndex((l) => l.lead_time_days === 7 && l.service_level_bp === 9500);
    return i >= 0 ? i : 0;
  });
  const line = detail.lines[index];
  return (
    <div className="stack">
      <SalesChart history={detail.history} forecast={detail.forecast} closedWeekdays={detail.closed_weekdays} unit={detail.unit} />
      {detail.skipped_reason ? (
        <Empty title={`No quantity: ${detail.skipped_reason}`}>
          {detail.skipped_reason === "lead time beyond calibration" || detail.skipped_reason === "insufficient observed history" || detail.skipped_reason === "unit not calibrated"
            ? "Add min_stock and max_stock for this item in the items file to get a rule-based (M0) quantity."
            : "Fix the catalog data named above and plan again."}
        </Empty>
      ) : null}
      {detail.lines.length > 1 ? (
        <Field label="Setting" htmlFor="line-setting">
          <select id="line-setting" value={index} onChange={(e) => setIndex(Number(e.target.value))}>
            {detail.lines.map((l, i) => (
              <option key={i} value={i}>
                lead time {l.lead_time_days} days, service level {Math.round(l.service_level_bp / 100)}%
              </option>
            ))}
          </select>
        </Field>
      ) : null}
      {line ? <Explanation line={line} unit={detail.unit} /> : null}
    </div>
  );
}

export function ItemPage({ runId, seriesId }: { runId: string; seriesId: string }) {
  const detail = useLoad(
    () => get<SeriesDetail>(`/runs/${encodeURIComponent(runId)}/series/${encodeURIComponent(seriesId)}`),
    `${runId}/${seriesId}`,
  );
  const title = detail.data ? `${detail.data.item_id}${detail.data.item_name ? ` · ${detail.data.item_name}` : ""}` : "Item";
  return (
    <Page
      title={title}
      intro={
        <>
          {detail.data ? `Store ${detail.data.store_id} · ` : ""}
          <Link to={`/plans/${runId}`}>back to plan {shortId(runId)}</Link>
        </>
      }
    >
      <Async loaded={detail} loadingLabel="Loading the item…">
        {(d) => <Body detail={d} />}
      </Async>
    </Page>
  );
}
