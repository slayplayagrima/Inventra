import { type CatalogImport, type CatalogItem, type Dataset, get, type Job, type Run } from "../api";
import { RunStatus } from "../components/Badges";
import { Page } from "../components/Layout";
import { Async, Empty } from "../components/States";
import { shortId, when } from "../format";
import { useLoad } from "../hooks";
import { Link } from "../router";

interface Overview {
  datasets: Dataset[];
  runs: Run[];
  jobs: Job[];
  items: CatalogItem[];
  imports: CatalogImport[];
}

const loadOverview = async (): Promise<Overview> => {
  const [datasets, runs, jobs, items, imports] = await Promise.all([
    get<Dataset[]>("/datasets"),
    get<Run[]>("/runs?limit=100"),
    get<Job[]>("/jobs"),
    get<CatalogItem[]>("/catalog/items?limit=1"),
    get<CatalogImport[]>("/catalog/imports"),
  ]);
  return { datasets, runs, jobs, items, imports };
};

export interface Step {
  done: boolean;
  label: string;
  to: string;
  hint: string;
}

/** What the shop still has to do before (and after) a plan, in order. */
export function nextSteps(o: Overview): Step[] {
  const shop = o.datasets.find((d) => d.origin === "import");
  const kinds = new Set(o.imports.map((i) => i.kind));
  const ok = (r: Run) => r.status === "succeeded";
  const forShop = (kind: string) =>
    o.runs.some((r) => ok(r) && r.kind === kind && shop && r.dataset_id === shop.id);
  const supply = o.runs.some(
    (r) => ok(r) && r.kind === "recommendation" && r.config.planner === "supply",
  );
  return [
    { done: !!shop, label: "Upload your sales history", to: "/upload", hint: "CSV or Excel, daily totals or bill lines" },
    { done: o.items.length > 0, label: "Upload your items", to: "/upload?kind=items", hint: "item codes and names, optional min/max stock" },
    { done: kinds.has("suppliers") && kinds.has("supplier-items"), label: "Upload suppliers and supply terms", to: "/upload?kind=suppliers", hint: "lead times, pack sizes, MOQs, costs" },
    { done: kinds.has("stock-counts"), label: "Count your stock", to: "/stock", hint: "a dated count per item; old or inconsistent counts are flagged" },
    { done: o.runs.some((r) => ok(r) && r.kind === "calibration"), label: "Import the uncertainty calibration", to: "/upload?section=calibration", hint: "the benchmark export; it is labelled 'transferred' for your data" },
    { done: forShop("validation"), label: "Check the uncertainty on your own history", to: "/run", hint: "needs several months of sales; until it passes, lines are M1 provisional" },
    { done: supply, label: "Make a supply plan", to: "/run", hint: "what to order from whom, and why" },
  ];
}

export function HomePage() {
  const overview = useLoad(loadOverview, "home");
  return (
    <Page title="Overview" intro="Where your data stands and what to do next.">
      <Async loaded={overview}>
        {(o) => {
          const steps = nextSteps(o);
          const plans = o.runs.filter((r) => r.kind === "recommendation" && r.status === "succeeded");
          const running = o.jobs.filter((j) => j.status === "running");
          const sales = o.datasets.filter((d) => d.origin !== "calibration-reference");
          return (
            <div className="grid">
              <div className="card">
                <h2>Next steps</h2>
                <ol className="steps">
                  {steps.map((s) => (
                    <li key={s.label} className={s.done ? "done" : ""}>
                      <span className="tick" aria-hidden="true">
                        {s.done ? "✓" : "○"}
                      </span>
                      <span>
                        {s.done ? s.label : <Link to={s.to}>{s.label}</Link>}
                        <span className="muted"> — {s.hint}</span>
                        <span className="sr-only">{s.done ? " (done)" : " (to do)"}</span>
                      </span>
                    </li>
                  ))}
                </ol>
              </div>
              <div className="card">
                <h2>Latest plans</h2>
                {running.length > 0 ? (
                  <p className="notice">
                    A {running[0]?.kind} job is running. <Link to="/run">See progress</Link>.
                  </p>
                ) : null}
                {plans.length === 0 ? (
                  <Empty title="No plan yet">
                    <Link to="/run">Make your first plan</Link> once sales are uploaded.
                  </Empty>
                ) : (
                  <ul className="list">
                    {plans.slice(0, 5).map((r) => (
                      <li key={r.id}>
                        <Link to={`/plans/${r.id}`}>
                          {r.config.planner === "supply" ? "Supply plan" : "Grid plan"} {shortId(r.id)}
                        </Link>{" "}
                        <span className="muted">{when(r.finished_at)}</span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
              <div className="card wide">
                <h2>Sales datasets</h2>
                {sales.length === 0 ? (
                  <Empty title="No sales uploaded yet">
                    <Link to="/upload">Upload a sales file</Link> to start.
                  </Empty>
                ) : (
                  <table>
                    <thead>
                      <tr>
                        <th scope="col">Dataset</th>
                        <th scope="col">Source</th>
                        <th scope="col">Series</th>
                        <th scope="col">Days</th>
                        <th scope="col">Loaded</th>
                      </tr>
                    </thead>
                    <tbody>
                      {sales.map((d) => (
                        <tr key={d.id}>
                          <td>
                            <code>{shortId(d.id)}</code> <span className="muted">{d.origin}</span>
                          </td>
                          <td>{d.source}</td>
                          <td className="num">{d.n_series}</td>
                          <td>
                            {d.first_day ?? "–"} to {d.last_day ?? "–"}
                          </td>
                          <td>{when(d.loaded_at)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>
              <div className="card wide">
                <h2>Recent runs</h2>
                {o.runs.length === 0 ? (
                  <Empty title="No runs yet" />
                ) : (
                  <ul className="list">
                    {o.runs.slice(0, 8).map((r) => (
                      <li key={r.id}>
                        <Link to={`/runs/${r.id}`}>
                          {r.kind} {shortId(r.id)}
                        </Link>{" "}
                        <RunStatus status={r.status} /> <span className="muted">{when(r.finished_at)}</span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </div>
          );
        }}
      </Async>
    </Page>
  );
}
