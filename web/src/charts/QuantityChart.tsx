import { useId } from "react";
import { label, linear, ticks } from "./scale";

const W = 760;
const H = 150;
const M = { top: 12, right: 24, bottom: 28, left: 150 };

/**
 * How the quantity comes about: expected demand over the protection window plus safety stock
 * gives the order-up-to level; the stock position (on hand + on order) is subtracted.
 */
export function QuantityChart({
  demand,
  safety,
  position,
  order,
  unit,
}: {
  demand: number;
  safety: number;
  position: number;
  order: number;
  unit: string;
}) {
  const id = useId();
  const level = demand + safety;
  const top = Math.max(1, level, position + order, position);
  const xTicks = ticks(top, 5);
  const xMax = xTicks[xTicks.length - 1] ?? top;
  const x = linear(0, xMax, M.left, W - M.right);
  const rowH = 30;
  const y1 = M.top + 8;
  const y2 = y1 + rowH + 18;
  const summary =
    `Expected demand ${label(demand)} plus safety stock ${label(safety)} gives an order-up-to level of ${label(level)} ${unit}. ` +
    `The stock position is ${label(position)}; the order is ${label(order)} ${unit}.`;
  return (
    <figure className="chart">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-labelledby={`${id}t ${id}d`}>
        <title id={`${id}t`}>How the order quantity is built</title>
        <desc id={`${id}d`}>{summary}</desc>
        {xTicks.map((t) => (
          <g key={t}>
            <line className="gridline" x1={x(t)} x2={x(t)} y1={M.top} y2={H - M.bottom} />
            <text className="axis" x={x(t)} y={H - M.bottom + 16} textAnchor="middle">
              {label(t)}
            </text>
          </g>
        ))}
        <text className="axis strong" x={M.left - 8} y={y1 + rowH / 2} dy="0.32em" textAnchor="end">
          order-up-to level
        </text>
        <rect className="seg-demand" x={x(0)} y={y1} width={Math.max(0, x(demand) - x(0))} height={rowH}>
          <title>{`expected demand ${label(demand)} ${unit}`}</title>
        </rect>
        <rect className="seg-safety" x={x(demand)} y={y1} width={Math.max(0, x(level) - x(demand))} height={rowH}>
          <title>{`safety stock ${label(safety)} ${unit}`}</title>
        </rect>
        <text className="axis strong" x={M.left - 8} y={y2 + rowH / 2} dy="0.32em" textAnchor="end">
          stock + order
        </text>
        <rect className="seg-stock" x={x(0)} y={y2} width={Math.max(0, x(position) - x(0))} height={rowH}>
          <title>{`stock position ${label(position)} ${unit}`}</title>
        </rect>
        <rect className="seg-order" x={x(Math.max(position, 0))} y={y2} width={Math.max(0, x(Math.max(position, 0) + order) - x(Math.max(position, 0)))} height={rowH}>
          <title>{`order ${label(order)} ${unit}`}</title>
        </rect>
        <line className="level" x1={x(level)} x2={x(level)} y1={M.top} y2={H - M.bottom} />
      </svg>
      <figcaption>
        <span className="key key-demand" /> expected demand <span className="key key-safety" /> safety stock{" "}
        <span className="key key-stock" /> stock position <span className="key key-order" /> order
        <span className="sr-only"> {summary}</span>
      </figcaption>
    </figure>
  );
}
