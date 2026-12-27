import { type FormEvent, useState } from "react";
import {
  type CatalogImport,
  type CatalogPreview,
  type Dataset,
  get,
  post,
  type SalesImportResult,
  type SalesPreview,
} from "../api";
import { Field, JsonBlock, MappingEditor, Problems, SampleTable, WEEKDAYS } from "../components/Fields";
import { Page } from "../components/Layout";
import { Async, ErrorBox } from "../components/States";
import { shortId } from "../format";
import { useAction, useLoad } from "../hooks";
import { Link, navigate, useLocation } from "../router";

const DATE_FORMATS = ["YYYY-MM-DD", "DD/MM/YYYY", "MM/DD/YYYY", "DD-MM-YYYY", "DD.MM.YYYY", "YYYY/MM/DD"];
const SALES_FIELDS = {
  daily: ["date", "store_id", "item_id", "units", "sell_price", "dept_id", "cat_id", "state_id", "unit", "returns_units"],
  lines: ["date", "timestamp", "store_id", "item_id", "units", "sell_price", "dept_id", "cat_id", "state_id", "unit", "is_return", "bill_id"],
} as const;
const SALES_REQUIRED = {
  daily: ["date", "store_id", "item_id", "units"],
  lines: ["store_id", "item_id", "units"],
} as const;

export const CATALOG_KINDS = {
  items: { label: "Items", fields: ["item_id", "name", "unit", "dept_id", "cat_id", "status", "min_stock", "max_stock"], required: ["item_id", "name"], asOf: false },
  "item-aliases": { label: "Item aliases (old codes)", fields: ["alias_code", "item_id", "reason", "note"], required: ["alias_code", "item_id"], asOf: false },
  suppliers: { label: "Suppliers", fields: ["supplier_id", "name", "currency", "min_order_value", "default_lead_time_days", "order_weekdays"], required: ["supplier_id", "name"], asOf: false },
  "supplier-items": { label: "Supply terms", fields: ["item_id", "supplier_id", "supplier_sku", "pack_size", "moq", "unit_cost", "lead_time_days", "preferred"], required: ["item_id", "supplier_id"], asOf: false },
  "open-orders": { label: "Open orders", fields: ["order_ref", "supplier_id", "store_id", "item_id", "qty_ordered", "qty_received", "order_day", "expected_day"], required: ["order_ref", "supplier_id", "store_id", "item_id", "qty_ordered"], asOf: true },
  "stock-counts": { label: "Stock counts", fields: ["store_id", "item_id", "on_hand", "counted_on", "note"], required: ["store_id", "item_id", "on_hand"], asOf: true },
} as const;
export type CatalogKind = keyof typeof CATALOG_KINDS;

const SECTIONS = [
  { id: "sales", label: "Sales history" },
  { id: "catalog", label: "Catalog and supply" },
  { id: "stock", label: "Stock file for a dataset" },
  { id: "calibration", label: "Calibration" },
] as const;

function mappingJson(mapping: Record<string, string>): string {
  return Object.keys(mapping).length > 0 ? JSON.stringify(mapping) : "";
}

function SalesSection() {
  const [file, setFile] = useState<File | null>(null);
  const [format, setFormat] = useState<"daily" | "lines">("daily");
  const [dateFormat, setDateFormat] = useState("");
  const [timezone, setTimezone] = useState("");
  const [sheet, setSheet] = useState("");
  const [mapping, setMapping] = useState<Record<string, string>>({});
  const [policy, setPolicy] = useState<"" | "zero" | "missing">("");
  const [closed, setClosed] = useState<string[]>([]);
  const [prefix, setPrefix] = useState("");
  const [aliases, setAliases] = useState(false);
  const [preview, setPreview] = useState<SalesPreview | null>(null);

  const form = (withRules: boolean) => {
    const data = new FormData();
    if (file) data.append("file", file);
    data.append("format", format);
    if (dateFormat) data.append("date_format", dateFormat);
    if (timezone) data.append("timezone", timezone);
    if (sheet) data.append("sheet", sheet);
    const json = mappingJson(mapping);
    if (json) data.append("column_mapping", json);
    if (format === "lines" && prefix) data.append("return_bill_prefix", prefix);
    if (withRules) {
      data.append("missing_day_policy", policy);
      if (closed.length) data.append("closed_weekdays", closed.join(","));
      if (aliases) data.append("apply_item_aliases", "true");
    }
    return data;
  };

  const check = useAction(async (first: boolean) => {
    const result = await post<SalesPreview>("/imports/sales/preview", form(false));
    setPreview(result);
    if (first) {
      if (Object.keys(mapping).length === 0) setMapping(result.suggested_mapping);
      if (closed.length === 0) setClosed(result.suggested_closed_weekdays);
      if (!prefix && result.suggested_return_bill_prefix) setPrefix(result.suggested_return_bill_prefix);
    }
    return result;
  });
  const save = useAction(() => post<SalesImportResult>("/imports/sales", form(true)));

  const onPreview = (e: FormEvent) => {
    e.preventDefault();
    save.reset();
    void check.run(preview === null);
  };

  return (
    <div className="card">
      <h2>Sales history</h2>
      <p className="muted">
        Nothing is saved until you press Import. Units are gross units sold; returns are kept apart
        and never subtracted from demand.
      </p>
      <form onSubmit={onPreview}>
        <div className="row">
          <Field label="File (CSV or .xlsx)" htmlFor="sales-file">
            <input
              id="sales-file"
              type="file"
              accept=".csv,.xlsx,text/csv"
              onChange={(e) => {
                setFile(e.target.files?.[0] ?? null);
                setPreview(null);
                setMapping({});
                setClosed([]);
                setPrefix("");
              }}
              required
            />
          </Field>
          <Field label="Rows are" htmlFor="sales-format">
            <select id="sales-format" value={format} onChange={(e) => setFormat(e.target.value as "daily" | "lines")}>
              <option value="daily">daily totals (store, item, date)</option>
              <option value="lines">bill lines (one row per line sold)</option>
            </select>
          </Field>
          <Field label="Dates are written as" htmlFor="sales-date" hint="never guessed; the preview lists the formats that fit">
            <select id="sales-date" value={dateFormat} onChange={(e) => setDateFormat(e.target.value)}>
              <option value="">YYYY-MM-DD (default)</option>
              {DATE_FORMATS.slice(1).map((f) => (
                <option key={f}>{f}</option>
              ))}
            </select>
          </Field>
          <Field label="Store timezone" htmlFor="sales-tz" hint="for timestamps without an offset, e.g. Europe/London">
            <input id="sales-tz" value={timezone} onChange={(e) => setTimezone(e.target.value)} />
          </Field>
          <Field label="Sheet (.xlsx)" htmlFor="sales-sheet" hint="default: the first sheet">
            <input id="sales-sheet" value={sheet} onChange={(e) => setSheet(e.target.value)} />
          </Field>
        </div>
        <button type="submit" disabled={!file || check.busy}>
          {check.busy ? "Reading…" : preview ? "Check again" : "Preview"}
        </button>
      </form>
      {check.error ? <ErrorBox error={check.error} title="The preview failed" /> : null}
      {preview ? (
        <div className="stack">
          <p className="notice">{preview.note}</p>
          {preview.date_format_candidates.length > 0 ? (
            <p>
              Date formats that read every sampled date: <strong>{preview.date_format_candidates.join(", ")}</strong>
            </p>
          ) : null}
          <MappingEditor
            idPrefix="sales-map"
            fields={SALES_FIELDS[format]}
            required={SALES_REQUIRED[format]}
            header={preview.header}
            mapping={mapping}
            onChange={setMapping}
          />
          <Problems errors={preview.errors} />
          <SampleTable rows={preview.sample} caption="The first rows as they would be read" />
          <form
            className="stack"
            onSubmit={(e) => {
              e.preventDefault();
              void save.run();
            }}
          >
            <fieldset>
              <legend>A day without a row for an item that is on sale means… (required)</legend>
              <label className="choice">
                <input type="radio" name="policy" value="zero" checked={policy === "zero"} onChange={() => setPolicy("zero")} />
                it sold nothing that day (the file lists sales only)
              </label>
              <label className="choice">
                <input type="radio" name="policy" value="missing" checked={policy === "missing"} onChange={() => setPolicy("missing")} />
                the day is missing (the file should have a row for every day, zeros included)
              </label>
            </fieldset>
            <fieldset>
              <legend>Weekdays the shop is always closed</legend>
              {preview.suggested_closed_weekdays.length > 0 ? (
                <p className="muted">Suggested from the file: {preview.suggested_closed_weekdays.join(", ")}</p>
              ) : null}
              <div className="row">
                {WEEKDAYS.map((d) => (
                  <label key={d} className="choice">
                    <input
                      type="checkbox"
                      checked={closed.includes(d)}
                      onChange={(e) => setClosed(e.target.checked ? [...closed, d] : closed.filter((x) => x !== d))}
                    />
                    {d}
                  </label>
                ))}
              </div>
            </fieldset>
            {format === "lines" ? (
              <Field label="Return bills start with" htmlFor="sales-prefix" hint="needs bill_id; other negative lines are stock adjustments">
                <input id="sales-prefix" value={prefix} onChange={(e) => setPrefix(e.target.value)} />
              </Field>
            ) : null}
            <label className="choice">
              <input type="checkbox" checked={aliases} onChange={(e) => setAliases(e.target.checked)} />
              rewrite old item codes with the stored item aliases
            </label>
            <button type="submit" disabled={!policy || save.busy}>
              {save.busy ? "Importing…" : "Import"}
            </button>
          </form>
          {save.error ? <ErrorBox error={save.error} title="The import was refused" /> : null}
          {save.result ? (
            <div className="state state-ok" role="status">
              <strong>{save.result.created ? "Imported" : "Already imported (same data and rules)"}</strong>
              <p>
                Dataset <code>{shortId(save.result.dataset_id)}</code> with {save.result.n_series} series.{" "}
                <Link to="/run">Make a plan</Link>
              </p>
              <JsonBlock value={save.result.gap_report} label="Gap report" />
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

function CatalogSection({ initial }: { initial: CatalogKind }) {
  const [kind, setKind] = useState<CatalogKind>(initial);
  const [file, setFile] = useState<File | null>(null);
  const [mapping, setMapping] = useState<Record<string, string>>({});
  const [asOf, setAsOf] = useState("");
  const [dateFormat, setDateFormat] = useState("");
  const [preview, setPreview] = useState<CatalogPreview | null>(null);
  const spec = CATALOG_KINDS[kind];

  const form = () => {
    const data = new FormData();
    if (file) data.append("file", file);
    const json = mappingJson(mapping);
    if (json) data.append("column_mapping", json);
    if (spec.asOf && asOf) data.append("as_of_day", asOf);
    if (dateFormat) data.append("date_format", dateFormat);
    return data;
  };
  const check = useAction(async (first: boolean) => {
    const result = await post<CatalogPreview>(`/catalog/${kind}/preview`, form());
    setPreview(result);
    if (first && Object.keys(mapping).length === 0) setMapping(result.suggested_mapping);
    return result;
  });
  const save = useAction(() => post<CatalogImport>(`/catalog/${kind}`, form()));
  const history = useLoad(() => get<CatalogImport[]>("/catalog/imports"), `imports-${save.result?.import_id ?? ""}`);

  const reset = () => {
    setPreview(null);
    setMapping({});
    save.reset();
    check.reset();
  };

  return (
    <div className="card">
      <h2>Catalog and supply files</h2>
      <p className="muted">
        Upload items before anything that names an item, and suppliers before supply terms and
        open orders. Each file is all or nothing: one bad row refuses it, with the row numbers.
      </p>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          save.reset();
          void check.run(preview === null);
        }}
      >
        <div className="row">
          <Field label="File kind" htmlFor="cat-kind">
            <select
              id="cat-kind"
              value={kind}
              onChange={(e) => {
                setKind(e.target.value as CatalogKind);
                reset();
              }}
            >
              {Object.entries(CATALOG_KINDS).map(([k, v]) => (
                <option key={k} value={k}>
                  {v.label}
                </option>
              ))}
            </select>
          </Field>
          <Field label="File (CSV or .xlsx)" htmlFor="cat-file">
            <input
              id="cat-file"
              type="file"
              accept=".csv,.xlsx,text/csv"
              onChange={(e) => {
                setFile(e.target.files?.[0] ?? null);
                reset();
              }}
              required
            />
          </Field>
          {spec.asOf ? (
            <Field
              label={kind === "open-orders" ? "Snapshot day" : "Count day for rows without counted_on"}
              htmlFor="cat-asof"
              hint="default: today"
            >
              <input id="cat-asof" type="date" value={asOf} onChange={(e) => setAsOf(e.target.value)} />
            </Field>
          ) : null}
          <Field label="Dates are written as" htmlFor="cat-date">
            <select id="cat-date" value={dateFormat} onChange={(e) => setDateFormat(e.target.value)}>
              <option value="">YYYY-MM-DD (default)</option>
              {DATE_FORMATS.slice(1).map((f) => (
                <option key={f}>{f}</option>
              ))}
            </select>
          </Field>
        </div>
        <button type="submit" disabled={!file || check.busy}>
          {check.busy ? "Reading…" : preview ? "Check again" : "Preview"}
        </button>
      </form>
      {check.error ? <ErrorBox error={check.error} title="The preview failed" /> : null}
      {preview ? (
        <div className="stack">
          <p className="notice">{preview.note}</p>
          <MappingEditor
            idPrefix="cat-map"
            fields={spec.fields}
            required={spec.required}
            mapping={mapping}
            onChange={setMapping}
          />
          <Problems errors={preview.errors} />
          <SampleTable rows={preview.sample} caption="The first rows as they would be read" />
          <button type="button" disabled={save.busy} onClick={() => void save.run()}>
            {save.busy ? "Saving…" : `Save ${spec.label.toLowerCase()}`}
          </button>
          {save.error ? <ErrorBox error={save.error} title="The file was refused" /> : null}
          {save.result ? (
            <div className="state state-ok" role="status">
              <strong>Saved</strong>
              <p>
                {["n_inserted", "n_updated", "n_unchanged"]
                  .filter((k) => save.result?.report[k] !== undefined)
                  .map((k) => `${k.slice(2)}: ${String(save.result?.report[k])}`)
                  .join(" · ")}
              </p>
              <JsonBlock value={save.result.report} label="Full report" />
            </div>
          ) : null}
        </div>
      ) : null}
      <h3>Files saved so far</h3>
      <Async loaded={history} isEmpty={(h) => h.length === 0} empty={<p className="muted">No catalog files yet.</p>}>
        {(h) => (
          <ul className="list">
            {h.slice(0, 10).map((i) => (
              <li key={i.import_id}>
                {CATALOG_KINDS[i.kind as CatalogKind]?.label ?? i.kind}{" "}
                <span className="muted">
                  {i.file_name ?? ""} {i.created_at ? new Date(i.created_at).toLocaleString("en-GB") : ""}
                </span>
              </li>
            ))}
          </ul>
        )}
      </Async>
    </div>
  );
}

function StockFileSection() {
  const datasets = useLoad(() => get<Dataset[]>("/datasets"), "datasets");
  const [dataset, setDataset] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [asOf, setAsOf] = useState("");
  const save = useAction(() => {
    const data = new FormData();
    if (file) data.append("file", file);
    data.append("dataset_id", dataset);
    if (asOf) data.append("as_of_day", asOf);
    return post<{ rows: number }>("/imports/stock", data);
  });
  return (
    <div className="card">
      <h2>Stock file for a dataset</h2>
      <p className="muted">
        store_id, item_id, on_hand and optionally on_order, for the series of one sales dataset.
        To enter one count by hand, use <Link to="/stock">Stock count</Link>.
      </p>
      <Async
        loaded={datasets}
        isEmpty={(d) => d.filter((x) => x.origin !== "calibration-reference").length === 0}
        empty={<p className="muted">Upload sales first.</p>}
      >
        {(list) => (
          <form
            onSubmit={(e) => {
              e.preventDefault();
              void save.run();
            }}
          >
            <div className="row">
              <Field label="Dataset" htmlFor="stock-ds">
                <select id="stock-ds" value={dataset} onChange={(e) => setDataset(e.target.value)} required>
                  <option value="">Choose…</option>
                  {list
                    .filter((d) => d.origin !== "calibration-reference")
                    .map((d) => (
                      <option key={d.id} value={d.id}>
                        {shortId(d.id)} · {d.source} · to {d.last_day}
                      </option>
                    ))}
                </select>
              </Field>
              <Field label="File" htmlFor="stock-file">
                <input id="stock-file" type="file" accept=".csv,.xlsx,text/csv" onChange={(e) => setFile(e.target.files?.[0] ?? null)} required />
              </Field>
              <Field label="Count day" htmlFor="stock-asof" hint="default: the dataset's last day">
                <input id="stock-asof" type="date" value={asOf} onChange={(e) => setAsOf(e.target.value)} />
              </Field>
            </div>
            <button type="submit" disabled={!file || !dataset || save.busy}>
              {save.busy ? "Saving…" : "Save stock"}
            </button>
          </form>
        )}
      </Async>
      {save.error ? <ErrorBox error={save.error} title="The stock file was refused" /> : null}
      {save.result ? (
        <p className="state state-ok" role="status">
          Saved {save.result.rows} counts.
        </p>
      ) : null}
    </div>
  );
}

function CalibrationSection() {
  const [file, setFile] = useState<File | null>(null);
  const save = useAction(() => {
    const data = new FormData();
    if (file) data.append("file", file);
    return post<{ calibration_run_id: string }>("/imports/calibration", data);
  });
  return (
    <div className="card">
      <h2>Calibration</h2>
      <p className="muted">
        The lead-time uncertainty export from the benchmark study (format 1 or 2). For your own
        data it is labelled <em>transferred</em>: calibrated on the M5 sample, not on your sales.
      </p>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          void save.run();
        }}
      >
        <Field label="Calibration file (.json)" htmlFor="cal-file">
          <input id="cal-file" type="file" accept=".json,application/json" onChange={(e) => setFile(e.target.files?.[0] ?? null)} required />
        </Field>
        <button type="submit" disabled={!file || save.busy}>
          {save.busy ? "Importing…" : "Import calibration"}
        </button>
      </form>
      {save.error ? <ErrorBox error={save.error} title="The calibration was refused" /> : null}
      {save.result ? (
        <p className="state state-ok" role="status">
          Imported as run <Link to={`/runs/${save.result.calibration_run_id}`}>{shortId(save.result.calibration_run_id)}</Link>.
        </p>
      ) : null}
    </div>
  );
}

export function UploadPage() {
  const { query } = useLocation();
  const kindParam = query.get("kind");
  const kind = (kindParam && kindParam in CATALOG_KINDS ? kindParam : "items") as CatalogKind;
  const section = query.get("section") ?? (kindParam ? "catalog" : "sales");
  return (
    <Page title="Upload" intro="Bring in your sales, catalog, supply terms and stock. Every file is previewed first.">
      <div className="tabs" role="tablist" aria-label="What to upload">
        {SECTIONS.map((s) => (
          <button
            key={s.id}
            type="button"
            role="tab"
            aria-selected={section === s.id}
            className={section === s.id ? "tab active" : "tab"}
            onClick={() => navigate(`/upload?section=${s.id}`, true)}
          >
            {s.label}
          </button>
        ))}
      </div>
      <div role="tabpanel">
        {section === "catalog" ? <CatalogSection initial={kind} /> : null}
        {section === "stock" ? <StockFileSection /> : null}
        {section === "calibration" ? <CalibrationSection /> : null}
        {section === "sales" ? <SalesSection /> : null}
      </div>
    </Page>
  );
}
