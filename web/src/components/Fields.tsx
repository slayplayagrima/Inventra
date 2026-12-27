import type { ReactNode } from "react";
import type { Json } from "../api";

export const WEEKDAYS = ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"] as const;

export function Field({
  label,
  htmlFor,
  hint,
  children,
}: {
  label: string;
  htmlFor: string;
  hint?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="field">
      <label htmlFor={htmlFor}>{label}</label>
      {children}
      {hint ? (
        <small id={`${htmlFor}-hint`} className="muted">
          {hint}
        </small>
      ) : null}
    </div>
  );
}

/** Canonical field -> the file's column. With `header`, columns are picked from a list. */
export function MappingEditor({
  fields,
  required,
  header,
  mapping,
  onChange,
  idPrefix,
}: {
  fields: readonly string[];
  required: readonly string[];
  header?: string[];
  mapping: Record<string, string>;
  onChange: (mapping: Record<string, string>) => void;
  idPrefix: string;
}) {
  const set = (field: string, column: string) => {
    const next = { ...mapping };
    if (column) next[field] = column;
    else delete next[field];
    onChange(next);
  };
  return (
    <table className="mapping">
      <caption>Which column holds each field (leave empty when the file has none)</caption>
      <thead>
        <tr>
          <th scope="col">Field</th>
          <th scope="col">Column in your file</th>
        </tr>
      </thead>
      <tbody>
        {fields.map((f) => {
          const id = `${idPrefix}-${f}`;
          return (
            <tr key={f}>
              <th scope="row">
                <label htmlFor={id}>
                  <code>{f}</code>
                  {required.includes(f) ? <span className="req"> required</span> : null}
                </label>
              </th>
              <td>
                {header ? (
                  <select id={id} value={mapping[f] ?? ""} onChange={(e) => set(f, e.target.value)}>
                    <option value="">(not in file)</option>
                    {header.map((h) => (
                      <option key={h} value={h}>
                        {h}
                      </option>
                    ))}
                  </select>
                ) : (
                  <input
                    id={id}
                    value={mapping[f] ?? ""}
                    placeholder={f}
                    onChange={(e) => set(f, e.target.value)}
                  />
                )}
              </td>
            </tr>
          );
        })}
      </tbody>
    </table>
  );
}

export function SampleTable({ rows, caption }: { rows: Json[]; caption: string }) {
  if (rows.length === 0) return null;
  const columns = Array.from(new Set(rows.flatMap((r) => Object.keys(r))));
  return (
    <div className="scroll">
      <table className="compact">
        <caption>{caption}</caption>
        <thead>
          <tr>
            {columns.map((c) => (
              <th key={c} scope="col">
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              {columns.map((c) => (
                <td key={c}>{r[c] === null || r[c] === undefined ? "" : String(r[c])}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Problems({ errors }: { errors: Json[] }) {
  if (errors.length === 0) return null;
  return (
    <div className="state state-error" role="alert">
      <strong>The file cannot be read as it is</strong>
      <ul>
        {errors.slice(0, 20).map((e, i) => (
          <li key={i}>
            {e.row !== undefined ? `row ${String(e.row)}: ` : ""}
            {String(e.message ?? e.msg ?? JSON.stringify(e))}
          </li>
        ))}
      </ul>
    </div>
  );
}

export function JsonBlock({ value, label }: { value: unknown; label: string }) {
  return (
    <details>
      <summary>{label}</summary>
      <pre className="json">{JSON.stringify(value, null, 2)}</pre>
    </details>
  );
}
