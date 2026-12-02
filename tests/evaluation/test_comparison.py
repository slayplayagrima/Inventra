"""Tests for the paired bootstrap, the majority-of-folds rule, verdicts and the report CLI."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import TinyM5
from inventra.data.pipeline import prepare
from inventra.evaluation.backtest import main
from inventra.evaluation.comparison import (
    BootstrapResult,
    FoldRule,
    fold_rule,
    paired_bootstrap,
    verdict,
)


def _per_series(shift: float, n_series: int = 40, n_folds: int = 3) -> pd.DataFrame:
    """Synthetic per-series results where model 'm' has MASE = reference MASE + shift."""
    rng = np.random.default_rng(0)
    rows = []
    for fold in range(n_folds):
        for index in range(n_series):
            base = rng.uniform(0.5, 1.5)
            for model, value in (("ref", base), ("m", base + shift)):
                rows.append(
                    {
                        "model": model,
                        "fold": f"test_{fold}",
                        "id": f"s{index}",
                        "segment": "smooth",
                        "mase": value,
                        "abs_err": value * 10,
                        "actual_scored": 10.0,
                        "n_scored": 28,
                    }
                )
    return pd.DataFrame(rows)


def test_bootstrap_detects_a_consistent_improvement() -> None:
    """A model better on every series gets an interval entirely below zero."""
    result = paired_bootstrap(_per_series(-0.1), "m", "ref", "smooth", "mase", n_boot=500)
    assert result.diff == pytest.approx(-0.1)
    assert result.ci_high < 0
    assert result.n_series == 40


def test_bootstrap_interval_covers_zero_when_there_is_no_difference() -> None:
    """Identical models give a zero difference and an interval containing zero."""
    result = paired_bootstrap(_per_series(0.0), "m", "ref", "smooth", "wape", n_boot=500)
    assert result.diff == pytest.approx(0.0)
    assert result.ci_low <= 0 <= result.ci_high


def test_bootstrap_is_reproducible_with_a_seed() -> None:
    """The same seed gives the same interval."""
    per = _per_series(-0.02)
    first = paired_bootstrap(per, "m", "ref", "smooth", "mase", n_boot=300, seed=7)
    second = paired_bootstrap(per, "m", "ref", "smooth", "mase", n_boot=300, seed=7)
    assert first == second


def test_fold_rule_counts_and_spread() -> None:
    """Better in 5 of 6 folds with mean improvement above the spread passes the rule."""
    folds = [f"test_{i}" for i in range(6)]
    ref = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    model = [0.8, 0.82, 0.79, 0.81, 0.8, 1.02]
    scores = pd.DataFrame(
        [
            {"model": name, "fold": fold, "group_type": "segment", "group": "lumpy", "mase": v}
            for name, values in (("ref", ref), ("m", model))
            for fold, v in zip(folds, values, strict=True)
        ]
    )
    rule = fold_rule(scores, "m", "ref", "lumpy", "mase")
    assert (rule.folds_better, rule.folds_worse, rule.n_folds) == (5, 1, 6)
    assert rule.mean_improvement == pytest.approx(np.mean(np.subtract(ref, model)))
    assert rule.better is (rule.mean_improvement > rule.spread)


def test_verdict_needs_both_checks() -> None:
    """'better' needs the interval below zero AND the fold rule; otherwise no verdict."""
    good_ci = BootstrapResult(0.8, 1.0, -0.2, -0.3, -0.1, 50)
    flat_ci = BootstrapResult(1.0, 1.0, 0.0, -0.1, 0.1, 50)
    bad_ci = BootstrapResult(1.2, 1.0, 0.2, 0.1, 0.3, 50)
    passes = FoldRule(6, 0, 6, 0.2, 0.05)
    fails = FoldRule(3, 3, 6, 0.01, 0.05)
    worse = FoldRule(0, 6, 6, -0.2, 0.05)
    assert verdict(good_ci, passes) == "better"
    assert verdict(good_ci, fails) == "no clear difference"
    assert verdict(flat_ci, passes) == "no clear difference"
    assert verdict(bad_ci, worse) == "worse"


def test_cli_writes_a_report(tiny_m5: TinyM5, tmp_path: Path) -> None:
    """The CLI runs the chosen models and writes a markdown report with the comparison."""
    config = tiny_m5.config.model_copy(update={"n_series": 100})
    panel = prepare(tiny_m5.settings, config).panel_path
    report = tmp_path / "report.md"
    code = main(
        [
            "--panel",
            str(panel),
            "--models",
            "seasonal_naive,croston,sba,tsb",
            "--report",
            str(report),
            "--bootstrap",
            "200",
        ]
    )
    assert code == 0
    text = report.read_text()
    assert "## Comparison with seasonal naive" in text
    assert "Measured backtest results" in text
    for model in ("croston", "sba", "tsb"):
        assert f"| {model} |" in text


def test_cli_rejects_bad_options(tiny_m5: TinyM5, capsys: pytest.CaptureFixture[str]) -> None:
    """Unknown models, tuning without tuning folds, or a report without the reference fail."""
    config = tiny_m5.config.model_copy(update={"n_series": 100})
    panel = str(prepare(tiny_m5.settings, config).panel_path)
    with pytest.raises(SystemExit):
        main(["--panel", panel, "--models", "prophet"])
    assert main(["--panel", panel, "--models", "croston", "--tune"]) == 2
    assert "tuning folds" in capsys.readouterr().err
    assert main(["--panel", panel, "--models", "croston", "--report", "x.md"]) == 2
