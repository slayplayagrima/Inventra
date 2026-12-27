const MODES: Record<string, { label: string; title: string; tone: string }> = {
  M2: {
    label: "M2 validated",
    title: "Uncertainty for this window was validated on your own sales history.",
    tone: "good",
  },
  M1: {
    label: "M1 provisional",
    title:
      "Uncertainty is provisional: calibrated elsewhere (the M5 benchmark), borrowed or not validated on your data.",
    tone: "warn",
  },
  M0: {
    label: "M0 rule-based",
    title: "Your own min/max rule: too little history, a weighed item or a window beyond calibration.",
    tone: "neutral",
  },
};

export function ModeBadge({ mode }: { mode: string | null }) {
  if (!mode) return <span className="muted">–</span>;
  const m = MODES[mode] ?? { label: mode, title: mode, tone: "neutral" };
  return (
    <span className={`badge badge-${m.tone}`} title={m.title}>
      {m.label}
    </span>
  );
}

export function StatusBadge({ status }: { status: string }) {
  const tone =
    status === "ok" ? "good" : status === "count this item" ? "bad" : "neutral";
  return <span className={`badge badge-${tone}`}>{status}</span>;
}

export function StockBadge({ check }: { check: string | null }) {
  if (!check || check === "ok") return null;
  if (check === "count_mismatch")
    return (
      <span className="badge badge-bad" title="The count disagrees with the previous count minus sales plus receipts.">
        count this item
      </span>
    );
  return (
    <span className="badge badge-warn" title="Demo stock or a count more than 14 days old.">
      stock unverified
    </span>
  );
}

export function RunStatus({ status }: { status: string }) {
  const tone = status === "succeeded" ? "good" : status === "failed" ? "bad" : "neutral";
  return <span className={`badge badge-${tone}`}>{status}</span>;
}
