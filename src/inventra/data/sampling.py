"""Deterministic stratified sampling of series.

Each stratum (by default store x category x demand pattern) gets an equal share of the target
size, capped at the number of eligible series it holds. Any shortfall from small strata is passed
on to strata that still have spare series, repeatedly, until the target is met or every series
is taken. Equal (not proportional) allocation is deliberate: it keeps rare patterns such as
lumpy or erratic demand well represented so models are compared across all of them.

"insufficient" series are never eligible. All randomness comes from one
`numpy.random.Generator(seed)` and strata are visited in sorted order, so the same profiles and
seed always give the same ids.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

DEFAULT_STRATA: tuple[str, ...] = ("store_id", "cat_id", "pattern")


def allocate(sizes: NDArray[np.int64], n: int, rng: np.random.Generator) -> NDArray[np.int64]:
    """Split `n` across strata of the given sizes: equal shares, capped, shortfall redistributed.

    When the remainder is smaller than the number of strata with spare capacity, the extra
    series go to a random (seeded) subset of those strata rather than always to the first ones.
    """
    alloc = np.zeros_like(sizes)
    remaining = int(min(n, int(sizes.sum())))
    while remaining > 0:
        spare = np.flatnonzero(alloc < sizes)
        share = remaining // spare.size
        if share == 0:
            lucky = rng.choice(spare, size=remaining, replace=False)
            alloc[lucky] += 1
            break
        add = np.minimum(share, sizes[spare] - alloc[spare])
        alloc[spare] += add
        remaining -= int(add.sum())
    return alloc


def stratified_sample(
    profiles: pd.DataFrame,
    n: int,
    seed: int,
    strata: Sequence[str] = DEFAULT_STRATA,
) -> list[str]:
    """Return a sorted list of `n` series ids (or all eligible ids if fewer are available)."""
    if n < 1:
        raise ValueError("n must be at least 1")
    missing = [name for name in ("id", "pattern", *strata) if name not in profiles.columns]
    if missing:
        raise ValueError(f"profiles is missing columns {missing}")
    eligible = profiles.loc[profiles["pattern"].astype("str") != "insufficient", ["id", *strata]]
    eligible = eligible.astype("str").sort_values([*strata, "id"], kind="stable")
    if eligible.empty:
        return []
    groups = [group["id"].to_numpy() for _, group in eligible.groupby(list(strata), sort=True)]
    sizes = np.array([len(ids) for ids in groups], dtype=np.int64)
    rng = np.random.default_rng(seed)
    alloc = allocate(sizes, n, rng)
    chosen: list[str] = []
    for ids, take in zip(groups, alloc, strict=True):
        if take:
            chosen.extend(str(value) for value in rng.choice(ids, size=int(take), replace=False))
    return sorted(chosen)
