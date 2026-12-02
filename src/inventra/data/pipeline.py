"""End-to-end M5 preparation: raw CSVs to a versioned daily panel in Parquet.

Steps, in order:

1. Checksum the three input files.
2. Read and validate the calendar.
3. Pass 1: stream the sales file, keep the configured stores, profile every series on days
   `1 .. profile_end_day` only.
4. Draw a stratified sample of series (store x category x pattern).
5. Pass 2: stream the sales file again and keep only the sampled rows.
6. Read prices for the sampled (store, item) pairs.
7. Build the long panel and add availability flags.
8. Validate and write `m5_panel_<hash12>.parquet` atomically.
9. Write the demand-segment companions, atomically:
   `demand_segments_<hash12>.csv` (full history, descriptive only) and
   `demand_segments_by_fold_<hash12>.csv` (each backtest fold's segments, computed from that
   fold's training window only).
10. Write the manifest, atomically.

The dataset hash is the SHA-256 of the pipeline config plus the input checksums, so the same
inputs and config always give the same file names and contents.
"""

import argparse
import hashlib
import json
import logging
import os
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import ValidationError

from inventra.config import PipelineConfig, Settings
from inventra.data.availability import add_availability_flags
from inventra.data.errors import DataValidationError
from inventra.data.m5_io import (
    file_sha256,
    iter_sales_chunks,
    read_calendar,
    read_prices,
    read_sales_header,
)
from inventra.data.panel import build_panel
from inventra.data.profiling import profile_chunk
from inventra.data.sampling import stratified_sample
from inventra.data.schemas import FLAG_COLUMNS, PANEL_SCHEMA, validate_frame
from inventra.evaluation.segments import descriptive_segments, fold_segments
from inventra.evaluation.splits import make_folds

logger = logging.getLogger(__name__)

CALENDAR_FILE = "calendar.csv"
SALES_FILE = "sales_train_evaluation.csv"
PRICES_FILE = "sell_prices.csv"
INPUT_FILES: tuple[str, ...] = (CALENDAR_FILE, SALES_FILE, PRICES_FILE)


@dataclass(frozen=True)
class PrepareResult:
    """Where the prepared dataset was written and what it contains."""

    dataset_hash: str
    panel_path: Path
    manifest_path: Path
    manifest: dict[str, Any]
    segments_path: Path
    segments_by_fold_path: Path


def dataset_hash(config: PipelineConfig, inputs: Sequence[dict[str, Any]]) -> str:
    """SHA-256 of the canonical JSON of the config and the input checksums."""
    payload = {"config": config.model_dump(mode="json"), "inputs": list(inputs)}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _atomic_write(target: Path, write: Callable[[Path], None]) -> None:
    """Write via a temporary file in the target's directory, then rename over the target."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".tmp")
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        write(tmp)
        tmp.chmod(0o644)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _file_entry(path: Path, n_rows: int) -> dict[str, Any]:
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": file_sha256(path),
        "n_rows": n_rows,
    }


def _counts(series: pd.Series) -> dict[str, int]:
    counts = series.astype("str").value_counts().sort_index()
    return {str(key): int(value) for key, value in counts.items()}


def prepare(settings: Settings, config: PipelineConfig) -> PrepareResult:
    """Run the full pipeline and return the output locations and manifest."""
    raw_dir = settings.raw_m5_dir
    missing = [name for name in INPUT_FILES if not (raw_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"missing input file(s) {missing} in {raw_dir}; see data/README.md for how to "
            "unzip the M5 files"
        )
    calendar_path, sales_path, prices_path = (raw_dir / name for name in INPUT_FILES)

    inputs = [
        {
            "name": name,
            "bytes": (raw_dir / name).stat().st_size,
            "sha256": file_sha256(raw_dir / name),
        }
        for name in INPUT_FILES
    ]
    digest = dataset_hash(config, inputs)
    logger.info("event=inputs_hashed dataset_hash=%s", digest[:12])

    calendar = read_calendar(calendar_path)
    header = read_sales_header(sales_path)
    if config.profile_end_day > header.n_days:
        raise DataValidationError(
            SALES_FILE,
            None,
            f"profile_end_day={config.profile_end_day} exceeds the {header.n_days} days available",
        )
    if header.n_days > len(calendar):
        raise DataValidationError(
            CALENDAR_FILE, "d", f"calendar has {len(calendar)} days, sales need {header.n_days}"
        )
    logger.info("event=calendar_read n_days=%d sales_days=%d", len(calendar), header.n_days)

    profiles = pd.concat(
        [
            profile_chunk(chunk, header.day_columns, config.profile_end_day)
            for chunk in iter_sales_chunks(sales_path, config.chunk_rows, config.stores)
        ],
        ignore_index=True,
    )
    absent = sorted(set(config.stores) - set(profiles["store_id"]))
    if absent:
        raise DataValidationError(SALES_FILE, "store_id", f"stores not found: {absent}")
    n_insufficient = int((profiles["pattern"].astype("str") == "insufficient").sum())
    logger.info("event=profiled n_series=%d n_insufficient=%d", len(profiles), n_insufficient)

    selected_ids = stratified_sample(profiles, config.n_series, config.seed)
    wanted = set(selected_ids)
    logger.info("event=sampled n_selected=%d", len(selected_ids))

    selected = pd.concat(
        [
            chunk.loc[chunk["id"].isin(wanted)].astype({"id": "str"})
            for chunk in iter_sales_chunks(sales_path, config.chunk_rows, config.stores)
        ],
        ignore_index=True,
    )
    pairs = selected[["store_id", "item_id"]].astype("str").drop_duplicates()
    prices = read_prices(prices_path, pairs)
    logger.info("event=prices_read n_rows=%d", len(prices))

    panel = build_panel(selected, calendar, prices)
    panel = add_availability_flags(panel, config)
    panel = validate_frame(PANEL_SCHEMA, panel, "panel")
    logger.info("event=panel_built n_rows=%d", len(panel))

    out_dir = settings.processed_dir
    stem = f"m5_panel_{digest[:12]}"
    panel_path = out_dir / f"{stem}.parquet"
    manifest_path = out_dir / f"{stem}.manifest.json"
    table = pa.Table.from_pandas(panel, preserve_index=False)
    _atomic_write(panel_path, lambda tmp: pq.write_table(table, tmp, compression="zstd"))

    folds = make_folds(header.n_days)
    segments_path = out_dir / f"demand_segments_{digest[:12]}.csv"
    by_fold_path = out_dir / f"demand_segments_by_fold_{digest[:12]}.csv"
    segment_tables = {
        segments_path: descriptive_segments(panel),
        by_fold_path: fold_segments(panel, folds),
    }
    for path, table_frame in segment_tables.items():
        csv_text = table_frame.to_csv(index=False, float_format="%.6f", lineterminator="\n")

        def _write_csv(tmp: Path, content: str = csv_text) -> None:
            tmp.write_text(content)

        _atomic_write(path, _write_csv)
    logger.info("event=segments_written n_folds=%d", len(folds))

    selected_profiles = profiles.loc[profiles["id"].isin(wanted)]
    strata = selected_profiles.astype({"store_id": "str", "cat_id": "str", "pattern": "str"})
    by_stratum = (
        strata.groupby(["store_id", "cat_id", "pattern"], observed=True)
        .size()
        .reset_index(name="n_series")
    )
    manifest: dict[str, Any] = {
        "dataset_hash": digest,
        "config": config.model_dump(mode="json"),
        "inputs": inputs,
        "n_series": len(selected_ids),
        "n_days": header.n_days,
        "date_range": {
            "start": panel["date"].min().date().isoformat(),
            "end": panel["date"].max().date().isoformat(),
        },
        "n_series_profiled": len(profiles),
        "n_insufficient_excluded": n_insufficient,
        "counts": {
            "by_store": _counts(strata["store_id"]),
            "by_cat": _counts(strata["cat_id"]),
            "by_pattern": _counts(strata["pattern"]),
            "by_store_cat_pattern": [
                {
                    "store_id": str(store),
                    "cat_id": str(cat),
                    "pattern": str(kind),
                    "n_series": int(n),
                }
                for store, cat, kind, n in by_stratum.itertuples(index=False, name=None)
            ],
        },
        "flag_rates": {name: round(float(panel[name].mean()), 6) for name in FLAG_COLUMNS},
        "n_rows": len(panel),
        "parquet": {
            "file": panel_path.name,
            "bytes": panel_path.stat().st_size,
            "sha256": file_sha256(panel_path),
        },
        "demand_segments": {
            "descriptive": _file_entry(segments_path, len(segment_tables[segments_path])),
            "by_fold": _file_entry(by_fold_path, len(segment_tables[by_fold_path])),
            "descriptive_note": "full history; dataset description only, never fold training",
            "folds": [
                {"name": fold.name, "kind": fold.kind, "cutoff_day": fold.cutoff_day}
                for fold in folds
            ],
        },
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"

    def _write_manifest(tmp: Path) -> None:
        tmp.write_text(text)

    _atomic_write(manifest_path, _write_manifest)
    logger.info("event=written panel=%s manifest=%s", panel_path, manifest_path)
    return PrepareResult(digest, panel_path, manifest_path, manifest, segments_path, by_fold_path)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="inventra-data", description="Prepare M5 data.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("prepare", help="build the versioned daily panel")
    run.add_argument("--n-series", type=int, help="number of series to sample")
    run.add_argument("--stores", help="comma-separated store ids, e.g. CA_1,TX_1")
    run.add_argument("--seed", type=int, help="sampling seed")
    run.add_argument("--data-dir", type=Path, help="data directory (default: ./data)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; returns a process exit code."""
    args = _build_parser().parse_args(argv)
    try:
        settings = Settings() if args.data_dir is None else Settings(data_dir=args.data_dir)
        overrides: dict[str, Any] = {}
        if args.n_series is not None:
            overrides["n_series"] = args.n_series
        if args.seed is not None:
            overrides["seed"] = args.seed
        if args.stores is not None:
            overrides["stores"] = tuple(s.strip() for s in args.stores.split(",") if s.strip())
        config = PipelineConfig(**overrides)
    except ValidationError as exc:
        print(f"error: invalid configuration: {exc}", file=sys.stderr)
        return 2
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s level=%(levelname)s logger=%(name)s %(message)s",
    )
    try:
        result = prepare(settings, config)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except DataValidationError as exc:
        print(f"error: invalid input data: {exc}", file=sys.stderr)
        return 1
    print(f"panel: {result.panel_path}")
    print(f"manifest: {result.manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
