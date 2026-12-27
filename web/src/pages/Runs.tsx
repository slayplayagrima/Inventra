import { useState } from "react";
import { get, type Json, type Run, type RunKind } from "../api";
import { RunStatus } from "../components/Badges";
import { Field, JsonBlock } from "../components/Fields";
import { Page } from "../components/Layout";
import { Async, Empty } from "../components/States";
import { pct, shortId, when } from "../format";
import { useLoad } from "../hooks";
import { Link } from "../router";

const KINDS: RunKind[] = ["recommendation", "forecast", "validation", "monitoring", "calibration"];

export function RunsPage() {
  const [kind, setKind] = useState<"" | RunKind>("");
  const runs = useLoad(() => get<Run[]>(`/runs?limit=200${kind ? `&kind=${kind}` : ""}`), `runs-${kind}`);
  return (
    <Page title="Runs" intro="Every stored run, with where its numbers came from. Runs are never changed after they finish.">
      <Field label="Kind" htmlFor="runs-kind">
        <select id="runs-kind" value={kind} onChange={(e) => setKind(e.target.value as "" | RunKind)}>
          <option value="">all</option>
          {KINDS.map((k) => (
            <option key={k}>{k}</option>
          ))}
        </select>
      </Field>
      <Async loaded={runs} isEmpty={(r) => r.length === 0} empty={<Empty title="No runs yet" />}>
        {(list) => (
          <table>
            <thead>
              <tr>
                <th scope="col">Run</th>
                <th scope="col">Kind</th>
                <th scope="col">Status</th>
                <th scope="col">Model</th>
                <th scope="col">Dataset</th>
                <th scope="col">Finished</th>
              </tr>
            </thead>
            <tbody>
              {list.map((r) => (
                <tr key={r.id}>
                  <td>
                    <Link to={`/runs/${r.id}`}>{shortId(r.id)}</Link>
                  </td>
                  <td>{r.kind}</td>
                  <td>
                    <RunStatus status={r.status} />
                  </td>
                  <td>{r.model}</td>
                  <td>
                    <code>{shortId(r.dataset_id)}</code>
                  </td>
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

interface Check {
  window_days: number;
  kind: string;
  segment: string;
  service_level: number;
  coverage: number | null;
  overall_coverage: number | null;
  n_windows: number;
  passed: boolean;
  reasons: string[];
}

function ValidationChecks({ metrics }: { metrics: Json }) {
  const checks = (metrics.checks as Check[] | undefined) ?? [];
  const origins = metrics.n_origins as { calibration: number; validation: number } | undefined;
  const windows = metrics.n_windows as { calibration: number; validation: number } | undefined;
  const passed = checks.filter((c) => c.passed).length;
  return (
    <div className="card">
      <h2>Validation on this dataset</h2>
      <p>
        {passed} of {checks.length} checks passed
        {origins ? ` · origins: ${origins.calibration} to calibrate, ${origins.validation} to validate` : ""}
        {windows ? ` · windows: ${windows.calibration} and ${windows.validation}` : ""}.
      </p>
      {passed === 0 && checks.length > 0 ? (
        <p className="notice">
          No window passed, so every supply line stays M1 (provisional). The reasons below say which
          gate failed; more history usually fixes the origin and window counts.
        </p>
      ) : null}
      {checks.length === 0 ? null : (
        <div className="scroll">
          <table className="compact">
            <thead>
              <tr>
                <th scope="col">Window</th>
                <th scope="col">Segment</th>
                <th scope="col">Service level</th>
                <th scope="col" className="num">Coverage</th>
                <th scope="col" className="num">Windows</th>
                <th scope="col">Result</th>
              </tr>
            </thead>
            <tbody>
              {checks.map((c, i) => (
                <tr key={i}>
                  <td>
                    {c.window_days} days <span className="muted">{c.kind}</span>
                  </td>
                  <td>{c.segment}</td>
                  <td>{Math.round(c.service_level * 100)}%</td>
                  <td className="num">{pct(c.coverage)}</td>
                  <td className="num">{c.n_windows}</td>
                  <td>{c.passed ? <span className="badge badge-good">passed</span> : <span className="muted">{c.reasons.join("; ") || "failed"}</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

function MonitoringCells({ metrics }: { metrics: Json }) {
  const counts = metrics.counts as Record<string, number> | undefined;
  const demoted = (metrics.demoted as Json[] | undefined) ?? [];
  return (
    <div className="card">
      <h2>Monitoring</h2>
      {counts ? (
        <p>
          {Object.entries(counts)
            .map(([k, v]) => `${k.replace(/_/g, " ")}: ${v}`)
            .join(" · ")}
        </p>
      ) : null}
      <p>{demoted.length === 0 ? "No validated group was demoted." : `${demoted.length} validated groups were demoted to M1.`}</p>
    </div>
  );
}

export function RunDetailPage({ runId }: { runId: string }) {
  const run = useLoad(() => get<Run>(`/runs/${encodeURIComponent(runId)}`), runId);
  return (
    <Page title={`Run ${shortId(runId)}`} intro={<Link to="/runs">all runs</Link>}>
      <Async loaded={run}>
        {(r) => (
          <div className="stack">
            <div className="card">
              <dl className="kv-list">
                <div className="kv">
                  <dt>Kind</dt>
                  <dd>
                    {r.kind} <RunStatus status={r.status} />
                  </dd>
                </div>
                <div className="kv">
                  <dt>Model</dt>
                  <dd>{r.model}</dd>
                </div>
                <div className="kv">
                  <dt>Dataset</dt>
                  <dd>
                    <code>{r.dataset_id}</code>
                  </dd>
                </div>
                {r.parent_forecast_run_id ? (
                  <div className="kv">
                    <dt>Forecast run</dt>
                    <dd>
                      <Link to={`/runs/${r.parent_forecast_run_id}`}>{shortId(r.parent_forecast_run_id)}</Link>
                    </dd>
                  </div>
                ) : null}
                {r.parent_calibration_run_id ? (
                  <div className="kv">
                    <dt>Calibration run</dt>
                    <dd>
                      <Link to={`/runs/${r.parent_calibration_run_id}`}>{shortId(r.parent_calibration_run_id)}</Link>
                    </dd>
                  </div>
                ) : null}
                <div className="kv">
                  <dt>Code version</dt>
                  <dd>
                    <code>{r.code_version}</code>
                  </dd>
                </div>
                <div className="kv">
                  <dt>Started / finished</dt>
                  <dd>
                    {when(r.started_at)} / {when(r.finished_at)}
                  </dd>
                </div>
              </dl>
              {r.error ? (
                <div className="state state-error" role="alert">
                  <strong>The run failed</strong>
                  <p>{r.error}</p>
                </div>
              ) : null}
              {r.kind === "recommendation" && r.status === "succeeded" ? (
                <p>
                  <Link to={`/plans/${r.id}`}>Open the order list</Link>
                </p>
              ) : null}
            </div>
            {r.kind === "validation" ? <ValidationChecks metrics={r.metrics} /> : null}
            {r.kind === "monitoring" ? <MonitoringCells metrics={r.metrics} /> : null}
            <JsonBlock value={r.config} label="Configuration" />
            <JsonBlock value={r.metrics} label="Metrics" />
          </div>
        )}
      </Async>
    </Page>
  );
}
