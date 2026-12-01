"""Tests for deterministic stratified sampling."""

import numpy as np
import pandas as pd

from inventra.data.sampling import allocate, stratified_sample


def _profiles() -> pd.DataFrame:
    rows = []
    sizes = {
        ("CA_1", "FOODS", "smooth"): 30,
        ("CA_1", "FOODS", "lumpy"): 2,
        ("TX_1", "HOBBIES", "intermittent"): 10,
        ("WI_1", "HOUSEHOLD", "erratic"): 1,
        ("WI_1", "HOUSEHOLD", "insufficient"): 5,
    }
    for (store, cat, pattern), size in sizes.items():
        for index in range(size):
            rows.append(
                {
                    "id": f"{cat}_{pattern}_{index:03d}_{store}",
                    "store_id": store,
                    "cat_id": cat,
                    "pattern": pattern,
                }
            )
    return pd.DataFrame(rows)


def test_same_seed_same_ids_and_different_seed_differs() -> None:
    """Sampling is reproducible for a seed, and the seed actually matters."""
    profiles = _profiles()
    first = stratified_sample(profiles, 20, seed=1)
    assert first == stratified_sample(profiles, 20, seed=1)
    assert first == sorted(first)
    assert first != stratified_sample(profiles, 20, seed=2)


def test_strata_are_balanced_and_capped() -> None:
    """Small strata give everything they have; the shortfall goes to strata with spare series."""
    profiles = _profiles()
    chosen = set(stratified_sample(profiles, 20, seed=0))
    picked = profiles[profiles["id"].isin(chosen)].groupby("pattern").size().to_dict()
    assert picked["lumpy"] == 2
    assert picked["erratic"] == 1
    assert picked["smooth"] + picked["intermittent"] == 17
    assert abs(picked["smooth"] - picked["intermittent"]) <= 1
    assert "insufficient" not in picked


def test_n_larger_than_available_returns_all_eligible() -> None:
    """Asking for more than exists returns every eligible series and no insufficient ones."""
    profiles = _profiles()
    chosen = stratified_sample(profiles, 1000, seed=0)
    eligible = profiles.loc[profiles["pattern"] != "insufficient", "id"]
    assert chosen == sorted(eligible)


def test_allocate_meets_target_without_exceeding_caps() -> None:
    """Allocation sums to the target and never exceeds a stratum's size."""
    sizes = np.array([1, 3, 50, 7], dtype=np.int64)
    alloc = allocate(sizes, 20, np.random.default_rng(0))
    assert int(alloc.sum()) == 20
    assert (alloc <= sizes).all()
    assert alloc.tolist()[:2] == [1, 3]
