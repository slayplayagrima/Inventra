"""Lead-time uncertainty at more protection windows, and a check of interpolating between them.

The Step 6 study calibrated window errors at W = 9 and 14 days only. Supplier terms give other
windows (W = L + R for any lead time and order rhythm), so this procedure calibrates a grid of
**anchor** windows and checks, on windows that were never calibrated, whether q can be
interpolated between them:

1. **Anchors** W = 7, 9, 14, 21, 28, 35 (9 and 14 are the Step 6 windows, kept as anchors).
   The empirical error quantile q_a(e), with e = (A - F) / sqrt(F + 1), is calibrated per
   (model, segment, W, a) from tuning windows only (`leadtime.calibrate`), as in Step 6.
2. **Interpolation:** for 7 < W < 35, q is linear in W between the two neighbouring anchors.
   Nothing is extrapolated: W < 7 or W > 35 has no entry.
3. **Validation (test windows):** coverage P(A <= F + q sqrt(F + 1)) at every anchor with its own
   q, and at the **held-out** windows W = 10, 17 and 24 with the interpolated q. A check passes
   when |coverage - a| is within the overall tolerance over all series and within the segment
   tolerance in the segment (the Step 6 rule), at the checked service levels only.
4. **Statuses:** an anchor entry is "validated" when its own check passes. An interpolated entry
   is "validated" only when both neighbouring anchors pass **and** every held-out window passes
   for that (model, segment, a). Anything else is "not_validated"; unchecked service levels are
   "not_checked".

`window_calibration` is the procedure on window tables; the same function, with extra gates,
validates a shop's own history (`services.validation`). `run_window_study` applies it to the
M5 sample and writes docs/results/calibration-windows.md and a format-2 calibration export.
"""

import argparse
import json
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from inventra.config import PipelineConfig
from inventra.inventory import leadtime as lt
from inventra.inventory import study

ANCHORS: tuple[int, ...] = (7, 9, 14, 21, 28, 35)
HELD_OUT: tuple[int, ...] = (10, 17, 24)
REVIEW = 7
FORMAT_VERSION = 2


@dataclass(frozen=True)
class Rule:
    """When a check passes. The gates (`min_*`) are 0 for the M5 study."""

    tol_overall: float
    tol_segment: float
    check_alphas: tuple[float, ...]
    min_windows: int = 0
    min_origins: int = 0


M5_RULE = Rule(study.TOL_OVERALL, study.TOL_SEGMENT, study.CHECK_ALPHAS)


@dataclass
class WindowCalibration:
    """Entries for every window of the grid, and the checks behind their statuses."""

    entries: pd.DataFrame
    checks: pd.DataFrame
    anchors: tuple[int, ...]
    held_out: tuple[int, ...]
    info: dict[str, Any] = field(default_factory=dict)


def _origins(frame: pd.DataFrame) -> int:
    return int(frame[["fold", "offset"]].drop_duplicates().shape[0]) if len(frame) else 0


def _checked(alpha: float, rule: Rule) -> bool:
    return any(np.isclose(alpha, a) for a in rule.check_alphas)


def window_calibration(
    tune: pd.DataFrame,
    test: pd.DataFrame,
    alphas: Sequence[float],
    rule: Rule,
    first_test_cutoff: int,
    anchors: Sequence[int] = ANCHORS,
    held_out: Sequence[int] = HELD_OUT,
    extra_reasons: Mapping[tuple[str, str, int], list[str]] | None = None,
) -> WindowCalibration:
    """Calibrate anchors on `tune`, check anchors and held-out windows on `test`, give statuses.

    `tune` and `test` are `leadtime.window_table` frames (tune rows: kind "tune"). Segments that
    are missing at any anchor get no entries of their own and use the pooled "all" entries,
    which is also what serving falls back to. `extra_reasons` adds failed gates per
    (model, segment, window) (for example "does not beat seasonal naive").
    """
    anchors, held_out = tuple(sorted(anchors)), tuple(sorted(held_out))
    extra = extra_reasons or {}
    tune = tune[tune["window"].isin(anchors)]
    columns = ["model", "segment", "window", "alpha", "q", "n"]
    calibration = (
        lt.calibrate(tune, alphas, first_test_cutoff)
        if len(tune)
        else pd.DataFrame(columns=columns)
    )
    tune_origins = {
        (str(k[0]), int(str(k[1]))): _origins(g) for k, g in tune.groupby(["model", "window"])
    }
    # q per (model, segment, alpha): {anchor W: q}; a segment needs every anchor the pooled
    # entry has, otherwise it uses the pooled entries
    q: dict[tuple[str, str, float], dict[int, float]] = {}
    n: dict[tuple[str, str, int], int] = {}
    for r in calibration.to_dict("records"):
        key = (str(r["model"]), str(r["segment"]), round(float(r["alpha"]), 4))
        q.setdefault(key, {})[int(r["window"])] = float(r["q"])
        n[(str(r["model"]), str(r["segment"]), int(r["window"]))] = int(r["n"])
    for key in list(q):
        model, segment, alpha = key
        pooled = q.get((model, lt.ALL_SEGMENTS, alpha), {})
        if segment != lt.ALL_SEGMENTS and set(q[key]) != set(pooled):
            del q[key]

    def quantile(model: str, segment: str, alpha: float, window: int) -> float | None:
        anchors_q = q.get((model, segment, alpha)) or q.get((model, lt.ALL_SEGMENTS, alpha))
        return None if not anchors_q else lt.interpolate_quantile(anchors_q, window)

    checks = []
    checked_windows = sorted({*anchors, *held_out})
    for (model_key, window_key), group in test.groupby(["model", "window"]):
        model, window = str(model_key), int(str(window_key))
        if window not in checked_windows:
            continue
        group = group.reset_index(drop=True)
        actual = group["actual"].to_numpy(dtype=np.float64)
        forecast = group["forecast"].to_numpy(dtype=np.float64)
        segments = group["segment"].to_numpy(dtype=str)
        test_origins = _origins(group)
        for alpha in alphas:
            a = round(float(alpha), 4)
            per_row = np.array([quantile(model, s, a, window) for s in segments], dtype=object)
            known = np.array([v is not None for v in per_row], dtype=bool)
            values = np.where(known, per_row, np.nan).astype(np.float64)
            level = np.maximum(forecast + lt.empirical_safety_stock(forecast, values), 0.0)
            covered = actual <= level
            overall = float(covered[known].mean()) if known.any() else float("nan")
            for segment in (lt.ALL_SEGMENTS, *sorted(set(segments))):
                keep = known & (
                    np.ones(len(group), bool) if segment == lt.ALL_SEGMENTS else segments == segment
                )
                n_windows = int(keep.sum())
                coverage = float(covered[keep].mean()) if n_windows else float("nan")
                reasons = []
                if not _checked(a, rule):
                    reasons.append("service level not checked")
                if not n_windows:
                    reasons.append("no test windows")
                else:
                    if abs(overall - a) > rule.tol_overall:
                        reasons.append(
                            f"overall coverage {overall:.3f} outside {a}±{rule.tol_overall}"
                        )
                    if segment != lt.ALL_SEGMENTS and abs(coverage - a) > rule.tol_segment:
                        reasons.append(
                            f"segment coverage {coverage:.3f} outside {a}±{rule.tol_segment}"
                        )
                if n_windows < rule.min_windows:
                    reasons.append(f"{n_windows} test windows, fewer than {rule.min_windows}")
                tune_n = tune_origins.get((model, window), 0)
                if rule.min_origins and window in anchors and tune_n < rule.min_origins:
                    reasons.append(f"{tune_n} calibration origins, fewer than {rule.min_origins}")
                if test_origins < rule.min_origins:
                    reasons.append(f"{test_origins} test origins, fewer than {rule.min_origins}")
                reasons.extend(extra.get((model, segment, window), []))
                checks.append(
                    {
                        "model": model,
                        "window": window,
                        "kind": "anchor" if window in anchors else "held-out",
                        "alpha": a,
                        "segment": segment,
                        "overall_coverage": overall,
                        "coverage": coverage,
                        "n_windows": n_windows,
                        "n_test_origins": test_origins,
                        "passed": not reasons,
                        "reasons": reasons,
                    }
                )
    check_frame = pd.DataFrame(
        checks,
        columns=[
            "model",
            "window",
            "kind",
            "alpha",
            "segment",
            "overall_coverage",
            "coverage",
            "n_windows",
            "n_test_origins",
            "passed",
            "reasons",
        ],
    )
    passed: dict[tuple[str, str, int, float], dict[str, Any]] = {
        (str(r["model"]), str(r["segment"]), int(r["window"]), round(float(r["alpha"]), 4)): {
            str(k): v for k, v in r.items()
        }
        for r in check_frame.to_dict("records")
    }

    def check(model: str, segment: str, window: int, alpha: float) -> dict[str, Any] | None:
        # segments without entries of their own were checked with the pooled q
        return passed.get((model, segment, window, alpha))

    entries = []
    for (model, segment, alpha), anchors_q in sorted(q.items()):
        lo, hi = min(anchors_q), max(anchors_q)
        for window in range(lo, hi + 1):
            value = lt.interpolate_quantile(anchors_q, window)
            if value is None:
                continue
            is_anchor = window in anchors_q
            own = check(model, segment, window, alpha)
            reasons = []
            if is_anchor:
                brackets = (window, window)
                if own is None:
                    reasons.append("no test windows")
                elif not own["passed"]:
                    reasons.extend(own["reasons"])
            else:
                brackets = (
                    max(w for w in anchors_q if w < window),
                    min(w for w in anchors_q if w > window),
                )
                for b in brackets:
                    c = check(model, segment, b, alpha)
                    if c is None or not c["passed"]:
                        reasons.append(f"anchor W={b} did not pass")
                held = [h for h in held_out if lo < h < hi]
                if not held:
                    reasons.append("no held-out window inside the anchor range")
                for h in held:
                    c = check(model, segment, h, alpha)
                    if c is None or not c["passed"]:
                        reasons.append(f"held-out W={h} did not pass")
            if not _checked(alpha, rule):
                status = "not_checked"
            else:
                status = "not_validated" if reasons else "validated"
            n_cal = min(n.get((model, segment, b), 0) for b in brackets)
            origins = min(tune_origins.get((model, b), 0) for b in brackets)
            entries.append(
                {
                    "model": model,
                    "segment": segment,
                    "lead_time_days": window - REVIEW,
                    "review_days": REVIEW,
                    "window_days": window,
                    "kind": "anchor" if is_anchor else "interpolated",
                    "service_level": alpha,
                    "error_quantile": value,
                    "status": status,
                    "overall_coverage": None if own is None else own["overall_coverage"],
                    "segment_coverage": None if own is None else own["coverage"],
                    "n_calibration_windows": n_cal,
                    "n_origins": origins,
                    "reasons": [] if status == "validated" else reasons,
                }
            )
    entry_frame = pd.DataFrame(entries)
    return WindowCalibration(entry_frame, check_frame, anchors, held_out)


def export(result: WindowCalibration, dataset_hash: str, source: str, scope: str) -> dict[str, Any]:
    """A format-2 calibration export (importable by `services.batch.import_calibration_bytes`).

    Lead times are W - 7 because the grid uses a 7-day review; what serving matches is the
    window W = L + R.
    """

    def clean(value: Any) -> Any:
        if isinstance(value, float) and not np.isfinite(value):
            return None
        if isinstance(value, np.generic):
            return value.item()
        return value

    entries = [
        {k: clean(v) for k, v in row.items() if k != "reasons"}
        for row in result.entries.to_dict("records")
    ]
    lead_ok = [e for e in entries if e["lead_time_days"] >= 0]
    return {
        "format_version": FORMAT_VERSION,
        "dataset_hash": dataset_hash,
        "source": source,
        "rule": {
            "overall_tolerance": M5_RULE.tol_overall,
            "segment_tolerance": M5_RULE.tol_segment,
            "checked_service_levels": list(M5_RULE.check_alphas),
            "interpolated_validated_when": "both neighbouring anchors and every held-out "
            "window pass",
        },
        "windows": {
            "anchors": list(result.anchors),
            "held_out": list(result.held_out),
            "interpolation": "q linear in W between neighbouring anchors; no extrapolation",
            "review_days": REVIEW,
        },
        "scope": scope,
        "entries": lead_ok,
        "checks": [
            {k: clean(v) for k, v in row.items()} for row in result.checks.to_dict("records")
        ],
    }


# --- the M5 study ----------------------------------------------------------------------------


def run_window_study(panel: pd.DataFrame, config: PipelineConfig) -> WindowCalibration:
    """Backtest as in Step 6, then calibrate the anchors and check every window on the test
    folds."""
    bt = study.backtests(panel, config)
    start = time.perf_counter()
    tune = pd.concat(
        [
            lt.window_table(
                bt.tune_paths[m], bt.sales, bt.stockout, study.OFFSETS, w, bt.first_test, m
            )
            for m in study.MODELS
            for w in ANCHORS
        ],
        ignore_index=True,
    )
    test = pd.concat(
        [
            lt.window_table(
                bt.test_paths[m], bt.sales, bt.stockout, study.OFFSETS, w, bt.last_day, m
            )
            for m in study.MODELS
            for w in sorted({*ANCHORS, *HELD_OUT})
        ],
        ignore_index=True,
    )
    result = window_calibration(tune, test, study.ALPHAS, M5_RULE, bt.first_test)
    result.info = {
        "first_test_cutoff": bt.first_test,
        "n_series": len(bt.sales),
        "calibration_windows": len(tune),
        "test_windows": len(test),
        "calibration_windows_by_w": {
            int(str(w)): int(c) for w, c in tune.groupby("window").size().items()
        },
        "calibration_origins_by_w": {
            int(str(w)): _origins(g)
            for w, g in tune[tune["model"] == study.MODELS[0]].groupby("window")
        },
        "backtest_seconds": round(bt.seconds, 1),
        "calibration_seconds": round(time.perf_counter() - start, 1),
    }
    return result


def render(result: WindowCalibration, provenance: Mapping[str, str]) -> str:
    """Markdown report; every number comes from `result`."""
    c = result.checks
    checked = c[c["alpha"].apply(lambda a: _checked(a, M5_RULE))]
    coverage = checked.pivot_table(
        index=["model", "kind", "window", "alpha"], columns="segment", values="coverage"
    ).reset_index()
    verdict = checked.pivot_table(
        index=["model", "kind", "window", "alpha"],
        columns="segment",
        values="passed",
        aggfunc="first",
    ).reset_index()
    e = result.entries
    counts = (
        e.groupby(["model", "kind", "status"]).size().rename("entries").reset_index()
        if len(e)
        else pd.DataFrame()
    )
    serving = e[
        (e["model"] == "kalman_ll_s7") & e["service_level"].apply(lambda a: _checked(a, M5_RULE))
    ]
    status_grid = serving.pivot_table(
        index=["service_level", "segment"], columns="window_days", values="status", aggfunc="first"
    ).replace({"validated": "V", "not_validated": "-"})
    status_grid = status_grid.reset_index()
    status_grid.columns = [str(col) for col in status_grid.columns]
    info = result.info
    by_w = info.get("calibration_windows_by_w", {})
    origins_by_w = info.get("calibration_origins_by_w", {})
    lines = [
        "# Lead-time uncertainty at more windows (M5 sample)",
        "",
        "All coverage numbers are measured on the M5 test folds with recorded (censored) sales",
        "as demand. They describe this 500-series sample, not any shop.",
        "",
        "## Provenance",
        "",
        *[f"- {k}: {v}" for k, v in provenance.items()],
        f"- series: {info.get('n_series')}; first test cutoff: day {info.get('first_test_cutoff')}",
        f"- calibration windows: {info.get('calibration_windows')}; "
        f"test windows: {info.get('test_windows')}",
        f"- backtests: {info.get('backtest_seconds')} s; "
        f"calibration and checks: {info.get('calibration_seconds')} s",
        "",
        "## Protocol (fixed before the test folds were scored)",
        "",
        f"- Anchors W = {', '.join(map(str, result.anchors))}: q calibrated per (model, segment,"
        " W, alpha) on tuning-fold windows that end on or before the first test cutoff (as in"
        " Step 6, review offsets 0, 7, 14 and 21 days).",
        "- Between anchors q is linear in W; nothing is extrapolated below the first or above the"
        " last anchor.",
        f"- Held-out W = {', '.join(map(str, result.held_out))} were never calibrated: they test"
        " the interpolation.",
        f"- A check passes when |coverage - alpha| <= {M5_RULE.tol_overall} over all series and"
        f" <= {M5_RULE.tol_segment} in the segment, at alpha in"
        f" {{{', '.join(str(a) for a in M5_RULE.check_alphas)}}}.",
        "- An anchor entry is validated when its own check passes. An interpolated entry is"
        " validated only when both neighbouring anchors and every held-out window pass for that"
        " (model, segment, alpha).",
        "",
        "## Calibration windows per anchor",
        "",
        "Longer windows have fewer tuning windows, because a window must end by the first test"
        " cutoff.",
        "",
        _table(
            pd.DataFrame(
                {
                    "W": list(by_w),
                    "windows (both models)": list(by_w.values()),
                    "fold-offset origins": [origins_by_w.get(w) for w in by_w],
                }
            )
        ),
        "",
        "## Test coverage (checked service levels)",
        "",
        _table(coverage),
        "",
        "## Check passed? (overall and segment tolerance)",
        "",
        _table(verdict),
        "",
        "## Entry statuses, Kalman LL+S7 (the served model)",
        "",
        "V = validated, - = not validated.",
        "",
        _table(status_grid),
        "",
        "## Entry counts",
        "",
        _table(counts) if len(counts) else "none",
        "",
        "## Limits",
        "",
        "- One 500-series sample from three stores; recorded sales understate demand during"
        " stockouts.",
        "- Test windows overlap (review offsets every 7 days), so they are not independent.",
        "- Lead times are taken as fixed; supplier lead-time variability is not modelled.",
        "",
    ]
    return "\n".join(lines)


def _table(frame: pd.DataFrame) -> str:
    return study._table(frame)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the window study, write the report and the format-2 calibration export."""
    parser = argparse.ArgumentParser(description="Calibrate and check more protection windows.")
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=Path("docs/results/calibration-windows.md"))
    parser.add_argument("--export-calibration", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        panel = pd.read_parquet(args.panel)
    except (FileNotFoundError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    manifest = args.panel.with_name(args.panel.name.replace(".parquet", ".manifest.json"))
    meta = json.loads(manifest.read_text()) if manifest.is_file() else {}
    config = PipelineConfig(**meta["config"]) if "config" in meta else PipelineConfig()
    try:
        result = run_window_study(panel, config)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    dataset_hash = str(meta.get("dataset_hash", "unknown"))
    provenance = {
        "panel": args.panel.name,
        "dataset hash": dataset_hash,
        "generated": datetime.now(UTC).date().isoformat(),
        "command": "python -m inventra.inventory.windows " + " ".join(argv or sys.argv[1:]),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render(result, provenance) + "\n")
    exported = export(
        result,
        dataset_hash,
        "inventra.inventory.windows (anchor calibration on tuning folds, test-fold checks)",
        "500-series M5 sample (CA_1, TX_1, WI_1); recorded (censored) sales as demand",
    )
    args.export_calibration.parent.mkdir(parents=True, exist_ok=True)
    args.export_calibration.write_text(json.dumps(exported, indent=2, sort_keys=True) + "\n")
    print(f"report: {args.report}")
    print(f"calibration: {args.export_calibration}")
    print(result.entries.groupby(["model", "kind", "status"]).size().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
