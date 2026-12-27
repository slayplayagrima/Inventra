import { useMemo, useState } from "react";
import { exportUrl, get, type PlanLine, type PlanLines, type Run } from "../api";
import { ModeBadge, StatusBadge, StockBadge } from "../components/Badges";
import { Field } from "../components/Fields";
import { Page } from "../components/Layout";
import { Async, Empty } from "../components/States";
import { money, num, shortId, when } from "../format";
import { useLoad } from "../hooks";
import { Link, navigate, useLocation } from "../router";

export function PlansPage() {
  const runs = useLoad(() => get<Run[]>("/runs?kind=recommendation&limit=100"), "plans");
  return (
    <Page title="Orders" intro="Every plan, newest first.">
      <Async
        loaded={runs}
        isEmpty={(r) => r.filter((x) => x.status === "succeeded").length === 0}
        empty={
          <Empty title="No plan yet">
            <Link to="/run">Make a plan</Link> to see what to order.
          </Empty>
        }
      >
        {(list) => (
          <table>
            <thead>
              <tr>
                <th scope="col">Plan</th>
                <th scope="col">Planner</th>
                <th scope="col">Dataset</th>
                <th scope="col">Lines</th>
                <th scope="col">Made</th>
              </tr>
            </thead>
            <tbody>
              {list
                .filter((r) => r.status === "succeeded")
                .map((r) => (
                  <tr key={r.id}>
                    <td>
                      <Link to={`/plans/${r.id}`}>{shortId(r.id)}</Link>
                    </td>
                    <td>{r.config.planner === "supply" ? `supply at ${Math.round(Number(r.config.service_level ?? 0) * 100)}%` : "grid"}</td>
                    <td>
                      <code>{shortId(r.dataset_id)}</code>
                    </td>
                    <td className="num">{num(Number(r.metrics.n_recommendations ?? NaN))}</td>
                    <td>{when(r.finished_at)}</td>
                  </tr>
                ))}
            </tbody>
          </table>
        )}
      </Async>
    </Page>
  );
}

type Filter = "all" | "order" | "count" | "skipped";

export function filterLines(lines: PlanLine[], filter: Filter, supplier: string, mode: string, search: string) {
  const q = search.trim().toLowerCase();
  return lines.filter((l) => {
    if (filter === "order" && !(l.status === "ok" && (l.order_quantity ?? 0) > 0)) return false;
    if (filter === "count" && l.status !== "count this item") return false;
    if (filter === "skipped" && (l.status === "ok" || l.status === "count this item")) return false;
    if (supplier && l.supplier_id !== supplier) return false;
    if (mode && l.mode !== mode) return false;
    if (q && !`${l.item_id} ${l.store_id}`.toLowerCase().includes(q)) return false;
    return true;
  });
}

function Summary({ lines }: { lines: PlanLine[] }) {
  const toOrder = lines.filter((l) => l.status === "ok" && (l.order_quantity ?? 0) > 0);
  const count = lines.filter((l) => l.status === "count this item").length;
  const skipped = lines.filter((l) => l.status !== "ok" && l.status !== "count this item").length;
  const value = toOrder.reduce((s, l) => s + (l.order_value ?? 0), 0);
  const currencies = Array.from(new Set(toOrder.map((l) => l.currency).filter(Boolean)));
  const modes = ["M2", "M1", "M0"].map((m) => [m, lines.filter((l) => l.mode === m).length] as const);
  return (
    <div className="tiles">
      <div className="tile">
        <span className="tile-value">{toOrder.length}</span>
        <span className="tile-label">items to order</span>
      </div>
      <div className="tile">
        <span className="tile-value">{currencies.length <= 1 ? money(value, currencies[0] ?? null) : "mixed"}</span>
        <span className="tile-label">order value (where costs are known)</span>
      </div>
      <div className="tile">
        <span className={`tile-value ${count ? "bad" : ""}`}>{count}</span>
        <span className="tile-label">to count first</span>
      </div>
      <div className="tile">
        <span className="tile-value">{skipped}</span>
        <span className="tile-label">without a quantity</span>
      </div>
      <div className="tile">
        <span className="tile-value small">{modes.map(([m, n]) => `${m}: ${n}`).join(" · ")}</span>
        <span className="tile-label">lines by mode</span>
      </div>
    </div>
  );
}

export function OrdersPage({ runId }: { runId: string }) {
  const { query } = useLocation();
  const level = query.get("service_level");
  const lead = query.get("lead_time_days");
  const params = new URLSearchParams();
  if (level) params.set("service_level", level);
  if (lead) params.set("lead_time_days", lead);
  const key = `${runId}?${params.toString()}`;
  const plan = useLoad(() => get<PlanLines>(`/runs/${encodeURIComponent(runId)}/lines?${params.toString()}`), key);
  const [filter, setFilter] = useState<Filter>("all");
  const [supplier, setSupplier] = useState("");
  const [mode, setMode] = useState("");
  const [search, setSearch] = useState("");

  return (
    <Page title={`Orders · plan ${shortId(runId)}`} intro="Click an item to see why it gets this quantity.">
      <Async loaded={plan} loadingLabel="Loading the order list…">
        {(p) => <OrdersBody plan={p} filter={filter} setFilter={setFilter} supplier={supplier} setSupplier={setSupplier} mode={mode} setMode={setMode} search={search} setSearch={setSearch} />}
      </Async>
    </Page>
  );
}

function OrdersBody(props: {
  plan: PlanLines;
  filter: Filter;
  setFilter: (f: Filter) => void;
  supplier: string;
  setSupplier: (s: string) => void;
  mode: string;
  setMode: (s: string) => void;
  search: string;
  setSearch: (s: string) => void;
}) {
  const { plan } = props;
  const supply = plan.planner === "supply";
  const suppliers = useMemo(
    () => Array.from(new Set(plan.lines.map((l) => l.supplier_id).filter((s): s is string => !!s))).sort(),
    [plan.lines],
  );
  const shown = filterLines(plan.lines, props.filter, props.supplier, props.mode, props.search);
  const level = String(plan.service_level);
  const setting = (lt: number | null, sl: number) => {
    const q = new URLSearchParams({ service_level: String(sl) });
    if (lt !== null) q.set("lead_time_days", String(lt));
    navigate(`/plans/${plan.run_id}?${q.toString()}`, true);
  };
  return (
    <>
      <div className="toolbar">
        <div className="downloads">
          <a className="button secondary" href={exportUrl(plan.run_id, "orders.csv", supply ? { service_level: level } : { service_level: level, lead_time_days: String(plan.lead_time_days ?? 7) })} download>
            Download order list (CSV)
          </a>
          {supply ? (
            <a className="button secondary" href={exportUrl(plan.run_id, "purchase-orders.csv")} download>
              Download purchase orders (CSV)
            </a>
          ) : null}
          <a className="button secondary" href={exportUrl(plan.run_id, "forecasts.csv")} download>
            Download forecasts (CSV)
          </a>
        </div>
        {plan.settings.length > 1 ? (
          <Field label="Setting" htmlFor="plan-setting">
            <select
              id="plan-setting"
              value={`${plan.lead_time_days ?? ""}|${plan.service_level}`}
              onChange={(e) => {
                const [lt, sl] = e.target.value.split("|");
                setting(lt ? Number(lt) : null, Number(sl));
              }}
            >
              {plan.settings.map((s) => (
                <option key={`${s.lead_time_days}|${s.service_level}`} value={`${s.lead_time_days ?? ""}|${s.service_level}`}>
                  {s.lead_time_days !== null ? `lead time ${s.lead_time_days} days, ` : ""}service level {Math.round(s.service_level * 100)}%
                </option>
              ))}
            </select>
          </Field>
        ) : null}
      </div>
      <Summary lines={plan.lines} />
      <div className="filters row">
        <Field label="Show" htmlFor="f-status">
          <select id="f-status" value={props.filter} onChange={(e) => props.setFilter(e.target.value as Filter)}>
            <option value="all">all items</option>
            <option value="order">items to order</option>
            <option value="count">count this item</option>
            <option value="skipped">without a quantity</option>
          </select>
        </Field>
        {supply ? (
          <>
            <Field label="Supplier" htmlFor="f-supplier">
              <select id="f-supplier" value={props.supplier} onChange={(e) => props.setSupplier(e.target.value)}>
                <option value="">all</option>
                {suppliers.map((s) => (
                  <option key={s}>{s}</option>
                ))}
              </select>
            </Field>
            <Field label="Mode" htmlFor="f-mode">
              <select id="f-mode" value={props.mode} onChange={(e) => props.setMode(e.target.value)}>
                <option value="">all</option>
                <option value="M2">M2 validated</option>
                <option value="M1">M1 provisional</option>
                <option value="M0">M0 rule-based</option>
              </select>
            </Field>
          </>
        ) : null}
        <Field label="Find item" htmlFor="f-search">
          <input id="f-search" type="search" value={props.search} onChange={(e) => props.setSearch(e.target.value)} />
        </Field>
      </div>
      {shown.length === 0 ? (
        <Empty title="No items match">Change the filters above.</Empty>
      ) : (
        <div className="scroll">
          <table className="orders">
            <caption className="sr-only">Order list</caption>
            <thead>
              <tr>
                <th scope="col">Item</th>
                <th scope="col">Store</th>
                <th scope="col">Status</th>
                {supply ? <th scope="col">Mode</th> : null}
                <th scope="col" className="num">Order</th>
                {supply ? <th scope="col">Supplier</th> : null}
                <th scope="col" className="num">Stock position</th>
                <th scope="col" className="num">Order-up-to</th>
                {supply ? <th scope="col" className="num">Value</th> : null}
                <th scope="col">Notes</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((l) => (
                <tr key={`${l.series_id}-${l.lead_time_days ?? ""}`} className={l.status === "count this item" ? "row-bad" : ""}>
                  <td>
                    <Link to={`/plans/${plan.run_id}/series/${encodeURIComponent(l.series_id)}`}>{l.item_id}</Link>
                  </td>
                  <td>{l.store_id}</td>
                  <td>
                    <StatusBadge status={l.status} />
                  </td>
                  {supply ? (
                    <td>
                      <ModeBadge mode={l.mode} />
                    </td>
                  ) : null}
                  <td className="num strong">{l.status === "ok" ? num(l.order_quantity) : "–"}</td>
                  {supply ? <td>{l.supplier_id ?? "–"}</td> : null}
                  <td className="num">{num(l.inventory_position)}</td>
                  <td className="num">{num(l.order_up_to_level)}</td>
                  {supply ? <td className="num">{money(l.order_value, l.currency)}</td> : null}
                  <td className="notes">
                    <StockBadge check={l.stock_check} />
                    {l.warnings.length > 0 ? (
                      <span className="muted" title={l.warnings.join("\n")}>
                        {" "}
                        {l.warnings.length} note{l.warnings.length > 1 ? "s" : ""}
                      </span>
                    ) : null}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
