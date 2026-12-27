import { useId } from "react";
import type { DayPoint } from "../api";
import { label, linear, ticks } from "./scale";

const W = 760;
const H = 260;
const M = { top: 16, right: 16, bottom: 34, left: 48 };
// Days without units that are not gaps: before launch, or a declared closing weekday.
const NOT_MISSING = ["prelaunch", "closed"];
const WEEKDAY = ["SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"];

function weekday(day: string): string {
  return WEEKDAY[new Date(`${day}T00:00:00Z`).getUTCDay()] as string;
}

/**
 * Recorded daily sales (bars) and the point forecast (line) for the days after the last sales
 * day. Closed weekdays are shaded; missing days are marked with a small cross, not drawn as 0.
 */
export function SalesChart({
  history,
  forecast,
  closedWeekdays,
  unit,
}: {
  history: DayPoint[];
  forecast: { day: string; forecast_mean: number }[];
  closedWeekdays: string[];
  unit: string;
}) {
  const id = useId();
  const days = [...history.map((h) => h.day), ...forecast.map((f) => f.day)];
  if (days.length === 0) return null;
  const top = Math.max(1, ...history.map((h) => h.units ?? 0), ...forecast.map((f) => f.forecast_mean));
  const yTicks = ticks(top);
  const yMax = yTicks[yTicks.length - 1] ?? top;
  const x = linear(0, days.length, M.left, W - M.right);
  const y = linear(0, yMax, H - M.bottom, M.top);
  const band = (W - M.left - M.right) / days.length;
  const split = history.length;
  const total = history.reduce((s, h) => s + (h.units ?? 0), 0);
  const fTotal = forecast.reduce((s, f) => s + f.forecast_mean, 0);
  const isMissing = (h: DayPoint) => h.units === null && !NOT_MISSING.includes(h.day_status ?? "");
  const missing = history.filter(isMissing).length;
  const line = forecast
    .map((f, i) => `${i === 0 ? "M" : "L"}${(x(split + i) + band / 2).toFixed(1)},${y(f.forecast_mean).toFixed(1)}`)
    .join(" ");
  const labelEvery = Math.max(1, Math.round(days.length / 8));
  const summary =
    `Recorded sales of the last ${history.length} days: ${label(total)} ${unit}` +
    (missing ? `, ${missing} missing days` : "") +
    `. Forecast for the next ${forecast.length} days: ${label(fTotal)} ${unit}.`;
  return (
    <figure className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-labelledby={`${id}t ${id}d`}>
        <title id={`${id}t`}>Recorded sales and forecast</title>
        <desc id={`${id}d`}>{summary}</desc>
        {days.map((d, i) =>
          closedWeekdays.includes(weekday(d)) ? (
            <rect key={`c${d}`} className="closed" x={x(i)} y={M.top} width={band} height={H - M.top - M.bottom} />
          ) : null,
        )}
        {yTicks.map((t) => (
          <g key={t}>
            <line className="gridline" x1={M.left} x2={W - M.right} y1={y(t)} y2={y(t)} />
            <text className="axis" x={M.left - 6} y={y(t)} dy="0.32em" textAnchor="end">
              {label(t)}
            </text>
          </g>
        ))}
        {history.map((h, i) =>
          h.units === null ? (
            !isMissing(h) ? null : (
              <text key={h.day} className="missing" x={x(i) + band / 2} y={H - M.bottom - 4} textAnchor="middle">
                ×
              </text>
            )
          ) : (
            <rect
              key={h.day}
              className="bar"
              x={x(i) + band * 0.12}
              y={y(h.units)}
              width={band * 0.76}
              height={Math.max(0, y(0) - y(h.units))}
            >
              <title>{`${h.day}: ${label(h.units)} ${unit}`}</title>
            </rect>
          ),
        )}
        {forecast.length > 0 ? (
          <>
            <line className="today" x1={x(split)} x2={x(split)} y1={M.top} y2={H - M.bottom} />
            <text className="axis" x={x(split) + 4} y={M.top + 10}>
              forecast
            </text>
            <path className="forecast" d={line} />
            {forecast.map((f, i) => (
              <circle key={f.day} className="forecast-dot" cx={x(split + i) + band / 2} cy={y(f.forecast_mean)} r={2.2}>
                <title>{`${f.day}: forecast ${label(f.forecast_mean)} ${unit}`}</title>
              </circle>
            ))}
          </>
        ) : null}
        <line className="axis-line" x1={M.left} x2={W - M.right} y1={y(0)} y2={y(0)} />
        {days.map((d, i) =>
          i % labelEvery === 0 ? (
            <text key={`l${d}`} className="axis" x={x(i) + band / 2} y={H - M.bottom + 16} textAnchor="middle">
              {d.slice(5)}
            </text>
          ) : null,
        )}
      </svg>
      <figcaption>
        <span className="key key-bar" /> recorded sales per day ({unit}) <span className="key key-line" /> forecast
        {closedWeekdays.length ? (
          <>
            {" "}
            <span className="key key-closed" /> closed ({closedWeekdays.join(", ")})
          </>
        ) : null}
        {missing ? ` · × missing day (${missing})` : ""}
        <span className="sr-only"> {summary}</span>
      </figcaption>
    </figure>
  );
}
