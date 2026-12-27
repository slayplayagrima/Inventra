// The only way the web app talks to the server: JSON over /api/v1, with the session cookie.
// Requests that change data send the session's CSRF token; the API key never reaches the
// browser after sign-in.

export const API = "/api/v1";

export class ApiError extends Error {
  readonly status: number;
  readonly details: unknown;

  constructor(status: number, message: string, details?: unknown) {
    super(message);
    this.status = status;
    this.details = details;
  }
}

let csrfToken: string | null = null;
let onSignedOut: (() => void) | null = null;

export function setCsrfToken(token: string | null): void {
  csrfToken = token;
}

export function setSignedOutHandler(handler: (() => void) | null): void {
  onSignedOut = handler;
}

function message(status: number, body: unknown): string {
  if (body && typeof body === "object" && "detail" in body) {
    const detail = (body as { detail: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail
        .map((d) => (d && typeof d === "object" && "msg" in d ? String(d.msg) : String(d)))
        .join("; ");
    }
  }
  if (status === 0) return "the server could not be reached";
  return `request failed (${status})`;
}

export async function request<T>(
  method: "GET" | "POST" | "DELETE",
  path: string,
  body?: unknown,
): Promise<T> {
  const headers: Record<string, string> = { Accept: "application/json" };
  let payload: BodyInit | undefined;
  if (body instanceof FormData) {
    payload = body;
  } else if (body !== undefined) {
    headers["Content-Type"] = "application/json";
    payload = JSON.stringify(body);
  }
  if (method !== "GET" && csrfToken) headers["X-CSRF-Token"] = csrfToken;
  let response: Response;
  try {
    response = await fetch(`${API}${path}`, {
      method,
      headers,
      body: payload,
      credentials: "same-origin",
    });
  } catch {
    throw new ApiError(0, message(0, null));
  }
  if (response.status === 204) return undefined as T;
  const text = await response.text();
  let parsed: unknown = null;
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = null;
    }
  }
  if (!response.ok) {
    if (response.status === 401 && path !== "/session" && onSignedOut) onSignedOut();
    const details =
      parsed && typeof parsed === "object" && "details" in parsed
        ? (parsed as { details: unknown }).details
        : parsed && typeof parsed === "object" && "errors" in parsed
          ? (parsed as { errors: unknown }).errors
          : undefined;
    throw new ApiError(response.status, message(response.status, parsed), details);
  }
  return parsed as T;
}

export const get = <T>(path: string) => request<T>("GET", path);
export const post = <T>(path: string, body?: unknown) => request<T>("POST", path, body);
export const del = <T>(path: string) => request<T>("DELETE", path);

/** Download links are plain GETs: the cookie authenticates them. */
export const exportUrl = (runId: string, file: string, query?: Record<string, string>) =>
  `${API}/exports/${encodeURIComponent(runId)}/${file}` +
  (query ? `?${new URLSearchParams(query).toString()}` : "");

// ---- shapes returned by the API (only the fields the app reads) ----

export type Json = Record<string, unknown>;

export interface SessionInfo {
  signed_in: boolean;
  csrf_token: string;
  expires_at: string;
}

export interface Dataset {
  id: string;
  origin: string;
  source: string;
  n_series: number;
  first_day: string | null;
  last_day: string | null;
  scope_note: string;
  loaded_at: string;
  import_format?: string | null;
  import_options?: Json | null;
  gap_report?: Json | null;
}

export type RunKind = "forecast" | "calibration" | "recommendation" | "validation" | "monitoring";

export interface Run {
  id: string;
  kind: RunKind;
  status: string;
  model: string;
  dataset_id: string;
  cutoff_day: string | null;
  horizon_days: number | null;
  parent_forecast_run_id: string | null;
  parent_calibration_run_id: string | null;
  code_version: string;
  config: Json;
  metrics: Json;
  error: string | null;
  started_at: string;
  finished_at: string;
}

export interface Job {
  id: string;
  kind: string;
  dataset_id: string;
  status: "running" | "succeeded" | "failed";
  created_at: string;
  finished_at: string | null;
  result: Record<string, unknown>;
  error: string | null;
}

export interface PlanLine {
  series_id: string;
  store_id: string;
  item_id: string;
  status: string;
  segment: string | null;
  lead_time_days: number | null;
  review_days: number | null;
  service_level: number | null;
  on_hand: number | null;
  on_order: number | null;
  stock_source: string | null;
  expected_demand_protection_window: number | null;
  safety_stock: number | null;
  order_up_to_level: number | null;
  inventory_position: number | null;
  order_quantity: number | null;
  days_of_cover: number | null;
  calibration_status: string | null;
  calibration_status_on_benchmark: string | null;
  warnings: string[];
  supplier_id: string | null;
  supplier_sku: string | null;
  pack_size: number | null;
  moq: number | null;
  unit_cost: number | null;
  currency: string | null;
  order_value: number | null;
  stock_counted_on: string | null;
  on_hand_counted: number | null;
  sold_since_count: number | null;
  on_order_source: string | null;
  quantity_steps: string | null;
  uncertainty: string | null;
  mode: string | null;
  stock_check: string | null;
}

export interface PlanLines {
  run_id: string;
  planner: "grid" | "supply";
  dataset_id: string;
  service_level: number;
  lead_time_days: number | null;
  settings: { lead_time_days: number | null; service_level: number }[];
  lines: PlanLine[];
}

export interface SeriesLine {
  lead_time_days: number;
  review_days: number;
  service_level_bp: number;
  case_pack: number;
  segment: string;
  calibration_status: string;
  expected_demand_lead_time: number;
  expected_demand_protection_window: number;
  safety_stock: number;
  order_up_to_level: number;
  inventory_position: number;
  order_quantity_raw: number;
  order_quantity: number;
  days_of_cover: number | null;
  planner: string;
  supplier_id: string | null;
  moq: number | null;
  unit_cost: number | null;
  order_value: number | null;
  mode: string | null;
  stock_check: string | null;
  breakdown: Json;
}

export interface DayPoint {
  day: string;
  units: number | null;
  day_status?: string;
}

export interface SeriesDetail {
  run_id: string;
  series_id: string;
  store_id: string;
  item_id: string;
  unit: string;
  item_name: string | null;
  lines: SeriesLine[];
  skipped_reason: string | null;
  forecast: { day: string; forecast_mean: number }[];
  history: DayPoint[];
  closed_weekdays: string[];
}

export interface CatalogItem {
  item_id: string;
  name: string;
  unit: string;
  status: string;
  min_stock: number | null;
  max_stock: number | null;
}

export interface CatalogImport {
  import_id: string;
  kind: string;
  report: Json;
  file_name?: string | null;
  created_at?: string | null;
}

export interface SalesPreview {
  note: string;
  format: string;
  header: string[];
  suggested_mapping: Record<string, string>;
  mapping_used: Record<string, string> | null;
  date_format_candidates: string[];
  suggested_closed_weekdays: string[];
  suggested_return_bill_prefix: string | null;
  sample: Json[];
  errors: Json[];
}

export interface CatalogPreview {
  kind: string;
  note: string;
  suggested_mapping: Record<string, string>;
  mapping_used: Record<string, string> | null;
  sample: Json[];
  report: Json | null;
  errors: Json[];
}

export interface SalesImportResult {
  dataset_id: string;
  created: boolean;
  n_series: number;
  gap_report: Json;
}
