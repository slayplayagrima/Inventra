import { type FormEvent, useEffect, useState } from "react";
import { type CatalogImport, type CatalogItem, get, type Json, type PlanLines, post, type Run } from "../api";
import { csv } from "../csv";
import { Field } from "../components/Fields";
import { Page } from "../components/Layout";
import { Async, Empty, ErrorBox } from "../components/States";
import { shortId } from "../format";
import { useAction, useLoad } from "../hooks";
import { Link, useLocation } from "../router";

interface ItemDetail {
  item_id: string;
  name: string;
  unit: string;
  stock_counts: Json[];
}

function today(): string {
  const d = new Date();
  return new Date(d.getTime() - d.getTimezoneOffset() * 60000).toISOString().slice(0, 10);
}

const loadFlagged = async (): Promise<{ run: Run | null; plan: PlanLines | null }> => {
  const runs = await get<Run[]>("/runs?kind=recommendation&limit=50");
  const run = runs.find((r) => r.status === "succeeded" && r.config.planner === "supply") ?? null;
  if (!run) return { run: null, plan: null };
  return { run, plan: await get<PlanLines>(`/runs/${run.id}/lines`) };
};

export function StockPage() {
  const { query } = useLocation();
  const items = useLoad(() => get<CatalogItem[]>("/catalog/items?limit=500"), "items");
  const flagged = useLoad(loadFlagged, "flagged");
  const [item, setItem] = useState(query.get("item") ?? "");
  const [store, setStore] = useState(query.get("store") ?? "");
  const [onHand, setOnHand] = useState("");
  const [countedOn, setCountedOn] = useState(today());
  const [note, setNote] = useState("");
  const [savedAt, setSavedAt] = useState(0);
  const detail = useLoad(
    () => (item ? get<ItemDetail>(`/catalog/items/${encodeURIComponent(item)}`) : Promise.resolve(null)),
    `${item}-${savedAt}`,
  );

  const stores = Array.from(new Set((flagged.data?.plan?.lines ?? []).map((l) => l.store_id))).sort();
  useEffect(() => {
    if (!store && stores.length === 1) setStore(stores[0] as string);
  }, [store, stores]);

  const save = useAction(async () => {
    const row: (string | number)[] = [store.trim(), item, onHand, countedOn, note.trim()];
    const body = csv(["store_id", "item_id", "on_hand", "counted_on", "note"], [row]);
    const data = new FormData();
    data.append("file", new File([body], "count.csv", { type: "text/csv" }));
    data.append("as_of_day", countedOn);
    const result = await post<CatalogImport>("/catalog/stock-counts", data);
    setSavedAt(Date.now());
    setOnHand("");
    setNote("");
    return result;
  });

  const submit = (e: FormEvent) => {
    e.preventDefault();
    void save.run();
  };

  const unit = detail.data?.unit ?? "units";

  return (
    <Page
      title="Stock count"
      intro="Enter what is on the shelf now. A count is saved like a stock-count file, and the next plan uses it."
    >
      <div className="grid">
        <form className="card" onSubmit={submit}>
          <h2>Enter a count</h2>
          <Async loaded={items} isEmpty={(i) => i.length === 0} empty={<Empty title="No items yet"><Link to="/upload?kind=items">Upload your items</Link> first.</Empty>}>
            {(list) => (
              <>
                <Field label="Item" htmlFor="count-item">
                  <select id="count-item" value={item} onChange={(e) => setItem(e.target.value)} required>
                    <option value="">Choose…</option>
                    {list.map((i) => (
                      <option key={i.item_id} value={i.item_id}>
                        {i.item_id} · {i.name}
                      </option>
                    ))}
                  </select>
                </Field>
                <Field label="Store" htmlFor="count-store" hint="the store code used in your sales file">
                  <input id="count-store" list="count-stores" value={store} onChange={(e) => setStore(e.target.value)} required />
                  <datalist id="count-stores">
                    {stores.map((s) => (
                      <option key={s} value={s} />
                    ))}
                  </datalist>
                </Field>
                <Field label={`On hand (${unit})`} htmlFor="count-qty">
                  <input id="count-qty" type="number" min="0" step="any" inputMode="decimal" value={onHand} onChange={(e) => setOnHand(e.target.value)} required />
                </Field>
                <Field label="Counted on" htmlFor="count-day">
                  <input id="count-day" type="date" value={countedOn} max={today()} onChange={(e) => setCountedOn(e.target.value)} required />
                </Field>
                <Field label="Note" htmlFor="count-note" hint="optional, e.g. 'after delivery'">
                  <input id="count-note" value={note} maxLength={200} onChange={(e) => setNote(e.target.value)} />
                </Field>
                <button type="submit" disabled={save.busy || !item || !store || onHand === ""}>
                  {save.busy ? "Saving…" : "Save count"}
                </button>
              </>
            )}
          </Async>
          {save.error ? <ErrorBox error={save.error} title="The count was refused" /> : null}
          {save.result ? (
            <p className="state state-ok" role="status">
              Count saved. <Link to="/run">Plan again</Link> to use it.
            </p>
          ) : null}
          {item ? (
            <Async loaded={detail}>
              {(d) =>
                d && d.stock_counts.length > 0 ? (
                  <div>
                    <h3>Latest counts of {d.item_id}</h3>
                    <ul className="list">
                      {d.stock_counts.map((c, i) => (
                        <li key={i}>
                          {String(c.store_id)}: {String(c.on_hand)} {d.unit} on {String(c.counted_on)}
                        </li>
                      ))}
                    </ul>
                  </div>
                ) : (
                  <p className="muted">No count yet for this item.</p>
                )
              }
            </Async>
          ) : null}
        </form>
        <div className="card">
          <h2>Items to count</h2>
          <Async loaded={flagged}>
            {({ run, plan }) => {
              if (!run || !plan) return <Empty title="No supply plan yet">Items to count appear after a supply plan.</Empty>;
              const lines = plan.lines.filter((l) => l.stock_check && l.stock_check !== "ok");
              if (lines.length === 0)
                return <Empty title="Nothing to count">Every count in plan {shortId(run.id)} is recent and consistent.</Empty>;
              return (
                <>
                  <p className="muted">From plan <Link to={`/plans/${run.id}`}>{shortId(run.id)}</Link>.</p>
                  <ul className="list">
                    {lines.map((l) => (
                      <li key={l.series_id}>
                        <button
                          type="button"
                          className="link"
                          onClick={() => {
                            setItem(l.item_id);
                            setStore(l.store_id);
                          }}
                        >
                          {l.item_id} in {l.store_id}
                        </button>{" "}
                        <span className={l.stock_check === "count_mismatch" ? "badge badge-bad" : "badge badge-warn"}>
                          {l.stock_check === "count_mismatch" ? "count this item" : "stock unverified"}
                        </span>
                        <div className="muted small">{l.warnings.find((w) => w.startsWith("count this item") || w.startsWith("stock unverified"))}</div>
                      </li>
                    ))}
                  </ul>
                </>
              );
            }}
          </Async>
        </div>
      </div>
    </Page>
  );
}
