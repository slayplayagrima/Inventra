import { useEffect, useState } from "react";
import { type Dataset, get, type Job, post, type Run } from "../api";
import { RunStatus } from "../components/Badges";
import { Field } from "../components/Fields";
import { Page } from "../components/Layout";
import { Async, ErrorBox } from "../components/States";
import { seconds, shortId, when } from "../format";
import { useAction, useLoad } from "../hooks";
import { Link } from "../router";

const LEVELS = [0.8, 0.9, 0.95, 0.98];
const POLL_MS = 2000;

/** Poll a job until it finishes. */
export function useJob(jobId: string | null): { job: Job | null; error: string | null } {
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    setJob(null);
    setError(null);
    if (!jobId) return;
    let live = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const tick = async () => {
      try {
        const next = await get<Job>(`/jobs/${jobId}`);
        if (!live) return;
        setJob(next);
        if (next.status === "running") timer = setTimeout(tick, POLL_MS);
      } catch (e) {
        if (live) setError(e instanceof Error ? e.message : String(e));
      }
    };
    void tick();
    return () => {
      live = false;
      if (timer) clearTimeout(timer);
    };
  }, [jobId]);
  return { job, error };
}

function JobPanel({ jobId }: { jobId: string }) {
  const { job, error } = useJob(jobId);
  const [, setNow] = useState(0);
  useEffect(() => {
    if (job?.status !== "running") return;
    const t = setInterval(() => setNow((n) => n + 1), 1000);
    return () => clearInterval(t);
  }, [job?.status]);
  if (error) return <p className="state state-error" role="alert">Could not follow the job: {error}</p>;
  if (!job) return <p className="state" role="status">Starting…</p>;
  const plan = job.result.recommendation_run_id as string | undefined;
  return (
    <div className="card job" aria-live="polite">
      <h3>
        {job.kind} job <code>{shortId(job.id)}</code> <RunStatus status={job.status} />
      </h3>
      {job.status === "running" ? (
        <>
          <div className="progress" role="progressbar" aria-label="Job running" aria-busy="true">
            <span />
          </div>
          <p className="muted">
            Running for {seconds(job.created_at)}. A large dataset can take several minutes; you can
            leave this page and come back.
          </p>
        </>
      ) : null}
      {job.status === "failed" ? (
        <div className="state state-error" role="alert">
          <strong>The job failed</strong>
          <p>{job.error}</p>
        </div>
      ) : null}
      {job.status === "succeeded" ? (
        <p>
          Finished in {seconds(job.created_at, job.finished_at)}.{" "}
          {plan ? <Link to={`/plans/${plan}`}>See the orders</Link> : null}
          {job.result.validation_run_id && !plan ? (
            <Link to={`/runs/${String(job.result.validation_run_id)}`}>See the validation result</Link>
          ) : null}
          {job.result.monitoring_run_id && !plan ? (
            <Link to={`/runs/${String(job.result.monitoring_run_id)}`}>See the monitoring result</Link>
          ) : null}
        </p>
      ) : null}
    </div>
  );
}

export function RunPage() {
  const datasets = useLoad(() => get<Dataset[]>("/datasets"), "datasets");
  const jobs = useLoad(() => get<Job[]>("/jobs"), "jobs");
  const calibrations = useLoad(() => get<Run[]>("/runs?kind=calibration&limit=20"), "cal");
  const [dataset, setDataset] = useState("");
  const [planner, setPlanner] = useState<"supply" | "grid">("supply");
  const [level, setLevel] = useState(0.95);
  const [demo, setDemo] = useState(false);
  const [jobId, setJobId] = useState<string | null>(null);

  useEffect(() => {
    const running = jobs.data?.find((j) => j.status === "running");
    if (running && !jobId) setJobId(running.id);
  }, [jobs.data, jobId]);

  useEffect(() => {
    const first = datasets.data?.find((d) => d.origin === "import") ?? datasets.data?.find((d) => d.origin !== "calibration-reference");
    if (first && !dataset) setDataset(first.id);
  }, [datasets.data, dataset]);

  const start = useAction(async (kind: "forecast" | "validation" | "monitoring") => {
    const body =
      kind === "forecast"
        ? { dataset_id: dataset, planner, service_level: level, seed_demo_stock: demo }
        : { dataset_id: dataset };
    const job = await post<Job>(`/jobs/${kind}`, body);
    setJobId(job.id);
    return job;
  });

  const hasCalibration = (calibrations.data ?? []).some((r) => r.status === "succeeded");

  return (
    <Page title="Run" intro="Make a plan, check the uncertainty on your own history, or score earlier plans.">
      <Async
        loaded={datasets}
        isEmpty={(d) => d.filter((x) => x.origin !== "calibration-reference").length === 0}
        empty={
          <div className="state state-empty">
            <strong>No sales yet</strong>
            <p>
              <Link to="/upload">Upload a sales file</Link> first.
            </p>
          </div>
        }
      >
        {(list) => (
          <div className="grid">
            <form
              className="card"
              onSubmit={(e) => {
                e.preventDefault();
                void start.run("forecast");
              }}
            >
              <h2>Plan</h2>
              <Field label="Dataset" htmlFor="run-ds">
                <select id="run-ds" value={dataset} onChange={(e) => setDataset(e.target.value)} required>
                  {list
                    .filter((d) => d.origin !== "calibration-reference")
                    .map((d) => (
                      <option key={d.id} value={d.id}>
                        {shortId(d.id)} · {d.source} · {d.n_series} series · to {d.last_day}
                      </option>
                    ))}
                </select>
              </Field>
              <fieldset>
                <legend>Planner</legend>
                <label className="choice">
                  <input type="radio" name="planner" checked={planner === "supply"} onChange={() => setPlanner("supply")} />
                  Supply plan: each item's supplier, lead time, packs, MOQ, stock and open orders
                </label>
                <label className="choice">
                  <input type="radio" name="planner" checked={planner === "grid"} onChange={() => setPlanner("grid")} />
                  Grid: every calibrated lead time and service level (for comparison)
                </label>
              </fieldset>
              {planner === "supply" ? (
                <Field label="Service level" htmlFor="run-level" hint="the share of order cycles meant to end without running out">
                  <select id="run-level" value={level} onChange={(e) => setLevel(Number(e.target.value))}>
                    {LEVELS.map((l) => (
                      <option key={l} value={l}>
                        {Math.round(l * 100)}%
                      </option>
                    ))}
                  </select>
                </Field>
              ) : null}
              <label className="choice">
                <input type="checkbox" checked={demo} onChange={(e) => setDemo(e.target.checked)} />
                write labelled demo stock for items without a count (never a real count; lines say so)
              </label>
              {!hasCalibration && !calibrations.loading ? (
                <p className="notice">
                  No calibration yet: <Link to="/upload?section=calibration">import one</Link> first.
                </p>
              ) : null}
              <button type="submit" disabled={!dataset || start.busy}>
                Start plan
              </button>
            </form>
            <div className="card">
              <h2>Check and monitor</h2>
              <p>
                <strong>Validation</strong> repeats the uncertainty check on this dataset's own history.
                Lines become M2 (validated) only for windows that pass every gate: at least 8 weekly
                origins in each half, 200 scored windows, coverage within 5 points, and a forecast
                that beats the naive and seasonal-naive references.
              </p>
              <button type="button" className="secondary" disabled={!dataset || start.busy} onClick={() => void start.run("validation")}>
                Run validation
              </button>
              <p>
                <strong>Monitoring</strong> scores earlier supply plans once newer sales cover their
                window, and demotes an M2 group that misses its service level.
              </p>
              <button type="button" className="secondary" disabled={!dataset || start.busy} onClick={() => void start.run("monitoring")}>
                Run monitoring
              </button>
            </div>
          </div>
        )}
      </Async>
      {start.error ? (
        <ErrorBox
          error={start.error}
          title={start.error.status === 409 ? "Another job is running" : "The job did not start"}
        />
      ) : null}
      {jobId ? <JobPanel jobId={jobId} /> : null}
      <Async loaded={jobs} isEmpty={(j) => j.length === 0} empty={null}>
        {(j) => (
          <div className="card">
            <h2>Jobs since the server started</h2>
            <ul className="list">
              {j.map((x) => (
                <li key={x.id}>
                  <button type="button" className="link" onClick={() => setJobId(x.id)}>
                    {x.kind} {shortId(x.id)}
                  </button>{" "}
                  <RunStatus status={x.status} /> <span className="muted">{when(x.created_at)}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </Async>
    </Page>
  );
}
