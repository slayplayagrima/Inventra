import type { ReactNode } from "react";
import type { ApiError } from "../api";
import type { Loaded } from "../hooks";

export function Loading({ label = "Loading…" }: { label?: string }) {
  return (
    <div className="state state-loading" role="status" aria-live="polite">
      <span className="spinner" aria-hidden="true" />
      {label}
    </div>
  );
}

export function Empty({ title, children }: { title: string; children?: ReactNode }) {
  return (
    <div className="state state-empty">
      <strong>{title}</strong>
      {children ? <div>{children}</div> : null}
    </div>
  );
}

function detailRows(details: unknown): string[] {
  if (!Array.isArray(details)) return [];
  return details.slice(0, 10).map((d) => {
    if (d && typeof d === "object") {
      const o = d as Record<string, unknown>;
      const where = o.row ?? o.rows ?? (Array.isArray(o.loc) ? o.loc.join(".") : undefined);
      const what = o.message ?? o.msg ?? o.reason ?? JSON.stringify(o);
      return where !== undefined ? `${String(where)}: ${String(what)}` : String(what);
    }
    return String(d);
  });
}

export function ErrorBox({
  error,
  retry,
  title = "Something went wrong",
}: {
  error: ApiError;
  retry?: () => void;
  title?: string;
}) {
  const rows = detailRows(error.details);
  return (
    <div className="state state-error" role="alert">
      <strong>{title}</strong>
      <p>{error.message}</p>
      {rows.length > 0 ? (
        <ul>
          {rows.map((r, i) => (
            <li key={i}>{r}</li>
          ))}
        </ul>
      ) : null}
      {retry ? (
        <button type="button" className="secondary" onClick={retry}>
          Try again
        </button>
      ) : null}
    </div>
  );
}

/** Loading, error and empty states for one loaded value, then the content. */
export function Async<T>({
  loaded,
  isEmpty,
  empty,
  loadingLabel,
  children,
}: {
  loaded: Loaded<T>;
  isEmpty?: (data: T) => boolean;
  empty?: ReactNode;
  loadingLabel?: string;
  children: (data: T) => ReactNode;
}) {
  if (loaded.error) return <ErrorBox error={loaded.error} retry={loaded.reload} />;
  if (loaded.loading && loaded.data === null) return <Loading label={loadingLabel} />;
  if (loaded.data === null) return <Loading label={loadingLabel} />;
  if (isEmpty?.(loaded.data)) return <>{empty}</>;
  return <>{children(loaded.data)}</>;
}
