# Lead-time uncertainty at more windows (M5 sample)

All coverage numbers are measured on the M5 test folds with recorded (censored) sales
as demand. They describe this 500-series sample, not any shop.

## Provenance

- panel: m5_panel_9a763a079358.parquet
- dataset hash: 9a763a079358cdfc3663295799edea7b6e7e16e39c46a44bb7d81569038e42b2
- generated: 2026-12-27
- command: python -m inventra.inventory.windows --panel data/processed/m5_panel_9a763a079358.parquet --export-calibration artifacts/inventory_calibration_windows_9a763a079358.json
- series: 500; first test cutoff: day 1773
- calibration windows: 61000; test windows: 199000
- backtests: 346.4 s; calibration and checks: 0.8 s

## Protocol (fixed before the test folds were scored)

- Anchors W = 7, 9, 14, 21, 28, 35: q calibrated per (model, segment, W, alpha) on tuning-fold windows that end on or before the first test cutoff (as in Step 6, review offsets 0, 7, 14 and 21 days).
- Between anchors q is linear in W; nothing is extrapolated below the first or above the last anchor.
- Held-out W = 10, 17, 24 were never calibrated: they test the interpolation.
- A check passes when |coverage - alpha| <= 0.03 over all series and <= 0.05 in the segment, at alpha in {0.9, 0.95}.
- An anchor entry is validated when its own check passes. An interpolated entry is validated only when both neighbouring anchors and every held-out window pass for that (model, segment, alpha).

## Calibration windows per anchor

Longer windows have fewer tuning windows, because a window must end by the first test cutoff.

| W | windows (both models) | fold-offset origins |
| --- | --- | --- |
| 7 | 12000 | 12 |
| 9 | 11000 | 11 |
| 14 | 11000 | 11 |
| 21 | 10000 | 10 |
| 28 | 9000 | 9 |
| 35 | 8000 | 8 |

## Test coverage (checked service levels)

| model | kind | window | alpha | all | erratic | intermittent | lumpy | smooth |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kalman_ll_s7 | anchor | 7 | 0.900 | 0.891 | 0.907 | 0.897 | 0.896 | 0.861 |
| kalman_ll_s7 | anchor | 7 | 0.950 | 0.945 | 0.956 | 0.949 | 0.946 | 0.926 |
| kalman_ll_s7 | anchor | 9 | 0.900 | 0.883 | 0.895 | 0.903 | 0.887 | 0.839 |
| kalman_ll_s7 | anchor | 9 | 0.950 | 0.940 | 0.959 | 0.941 | 0.950 | 0.905 |
| kalman_ll_s7 | anchor | 14 | 0.900 | 0.890 | 0.887 | 0.905 | 0.914 | 0.841 |
| kalman_ll_s7 | anchor | 14 | 0.950 | 0.942 | 0.957 | 0.950 | 0.950 | 0.905 |
| kalman_ll_s7 | anchor | 21 | 0.900 | 0.885 | 0.880 | 0.913 | 0.910 | 0.818 |
| kalman_ll_s7 | anchor | 21 | 0.950 | 0.942 | 0.956 | 0.951 | 0.949 | 0.904 |
| kalman_ll_s7 | anchor | 28 | 0.900 | 0.878 | 0.877 | 0.908 | 0.901 | 0.804 |
| kalman_ll_s7 | anchor | 28 | 0.950 | 0.941 | 0.965 | 0.951 | 0.953 | 0.885 |
| kalman_ll_s7 | anchor | 35 | 0.900 | 0.872 | 0.867 | 0.906 | 0.911 | 0.776 |
| kalman_ll_s7 | anchor | 35 | 0.950 | 0.936 | 0.959 | 0.953 | 0.946 | 0.874 |
| kalman_ll_s7 | held-out | 10 | 0.900 | 0.883 | 0.891 | 0.899 | 0.895 | 0.836 |
| kalman_ll_s7 | held-out | 10 | 0.950 | 0.941 | 0.959 | 0.944 | 0.952 | 0.905 |
| kalman_ll_s7 | held-out | 17 | 0.900 | 0.884 | 0.877 | 0.907 | 0.908 | 0.827 |
| kalman_ll_s7 | held-out | 17 | 0.950 | 0.941 | 0.957 | 0.949 | 0.950 | 0.898 |
| kalman_ll_s7 | held-out | 24 | 0.900 | 0.878 | 0.871 | 0.912 | 0.900 | 0.808 |
| kalman_ll_s7 | held-out | 24 | 0.950 | 0.939 | 0.957 | 0.948 | 0.951 | 0.890 |
| sba | anchor | 7 | 0.900 | 0.880 | 0.883 | 0.892 | 0.884 | 0.856 |
| sba | anchor | 7 | 0.950 | 0.938 | 0.946 | 0.938 | 0.942 | 0.925 |
| sba | anchor | 9 | 0.900 | 0.872 | 0.890 | 0.880 | 0.882 | 0.829 |
| sba | anchor | 9 | 0.950 | 0.930 | 0.939 | 0.929 | 0.947 | 0.900 |
| sba | anchor | 14 | 0.900 | 0.873 | 0.872 | 0.876 | 0.895 | 0.839 |
| sba | anchor | 14 | 0.950 | 0.933 | 0.943 | 0.930 | 0.948 | 0.909 |
| sba | anchor | 21 | 0.900 | 0.879 | 0.875 | 0.888 | 0.901 | 0.839 |
| sba | anchor | 21 | 0.950 | 0.933 | 0.947 | 0.933 | 0.955 | 0.891 |
| sba | anchor | 28 | 0.900 | 0.867 | 0.873 | 0.887 | 0.892 | 0.801 |
| sba | anchor | 28 | 0.950 | 0.930 | 0.951 | 0.927 | 0.964 | 0.869 |
| sba | anchor | 35 | 0.900 | 0.863 | 0.868 | 0.881 | 0.900 | 0.783 |
| sba | anchor | 35 | 0.950 | 0.926 | 0.956 | 0.922 | 0.968 | 0.845 |
| sba | held-out | 10 | 0.900 | 0.878 | 0.892 | 0.884 | 0.886 | 0.843 |
| sba | held-out | 10 | 0.950 | 0.936 | 0.942 | 0.934 | 0.950 | 0.912 |
| sba | held-out | 17 | 0.900 | 0.880 | 0.879 | 0.886 | 0.899 | 0.847 |
| sba | held-out | 17 | 0.950 | 0.939 | 0.946 | 0.938 | 0.957 | 0.908 |
| sba | held-out | 24 | 0.900 | 0.878 | 0.877 | 0.888 | 0.900 | 0.832 |
| sba | held-out | 24 | 0.950 | 0.935 | 0.951 | 0.935 | 0.960 | 0.886 |

## Check passed? (overall and segment tolerance)

| model | kind | window | alpha | all | erratic | intermittent | lumpy | smooth |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kalman_ll_s7 | anchor | 7 | 0.900 | True | True | True | True | True |
| kalman_ll_s7 | anchor | 7 | 0.950 | True | True | True | True | True |
| kalman_ll_s7 | anchor | 9 | 0.900 | True | True | True | True | False |
| kalman_ll_s7 | anchor | 9 | 0.950 | True | True | True | True | True |
| kalman_ll_s7 | anchor | 14 | 0.900 | True | True | True | True | False |
| kalman_ll_s7 | anchor | 14 | 0.950 | True | True | True | True | True |
| kalman_ll_s7 | anchor | 21 | 0.900 | True | True | True | True | False |
| kalman_ll_s7 | anchor | 21 | 0.950 | True | True | True | True | True |
| kalman_ll_s7 | anchor | 28 | 0.900 | True | True | True | True | False |
| kalman_ll_s7 | anchor | 28 | 0.950 | True | True | True | True | False |
| kalman_ll_s7 | anchor | 35 | 0.900 | True | True | True | True | False |
| kalman_ll_s7 | anchor | 35 | 0.950 | True | True | True | True | False |
| kalman_ll_s7 | held-out | 10 | 0.900 | True | True | True | True | False |
| kalman_ll_s7 | held-out | 10 | 0.950 | True | True | True | True | True |
| kalman_ll_s7 | held-out | 17 | 0.900 | True | True | True | True | False |
| kalman_ll_s7 | held-out | 17 | 0.950 | True | True | True | True | False |
| kalman_ll_s7 | held-out | 24 | 0.900 | True | True | True | True | False |
| kalman_ll_s7 | held-out | 24 | 0.950 | True | True | True | True | False |
| sba | anchor | 7 | 0.900 | True | True | True | True | True |
| sba | anchor | 7 | 0.950 | True | True | True | True | True |
| sba | anchor | 9 | 0.900 | True | True | True | True | False |
| sba | anchor | 9 | 0.950 | True | True | True | True | False |
| sba | anchor | 14 | 0.900 | True | True | True | True | False |
| sba | anchor | 14 | 0.950 | True | True | True | True | True |
| sba | anchor | 21 | 0.900 | True | True | True | True | False |
| sba | anchor | 21 | 0.950 | True | True | True | True | False |
| sba | anchor | 28 | 0.900 | False | False | False | False | False |
| sba | anchor | 28 | 0.950 | True | True | True | True | False |
| sba | anchor | 35 | 0.900 | False | False | False | False | False |
| sba | anchor | 35 | 0.950 | True | True | True | True | False |
| sba | held-out | 10 | 0.900 | True | True | True | True | False |
| sba | held-out | 10 | 0.950 | True | True | True | True | True |
| sba | held-out | 17 | 0.900 | True | True | True | True | False |
| sba | held-out | 17 | 0.950 | True | True | True | True | True |
| sba | held-out | 24 | 0.900 | True | True | True | True | False |
| sba | held-out | 24 | 0.950 | True | True | True | True | False |

## Entry statuses, Kalman LL+S7 (the served model)

V = validated, - = not validated.

| service_level | segment | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 | 30 | 31 | 32 | 33 | 34 | 35 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.900 | all | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V |
| 0.900 | erratic | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V |
| 0.900 | intermittent | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V |
| 0.900 | lumpy | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V |
| 0.900 | smooth | V | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| 0.950 | all | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V |
| 0.950 | erratic | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V |
| 0.950 | intermittent | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V |
| 0.950 | lumpy | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V | V |
| 0.950 | smooth | V | - | V | - | - | - | - | V | - | - | - | - | - | - | V | - | - | - | - | - | - | - | - | - | - | - | - | - | - |

## Entry counts

| model | kind | status | entries |
| --- | --- | --- | --- |
| kalman_ll_s7 | anchor | not_checked | 60 |
| kalman_ll_s7 | anchor | not_validated | 7 |
| kalman_ll_s7 | anchor | validated | 53 |
| kalman_ll_s7 | interpolated | not_checked | 230 |
| kalman_ll_s7 | interpolated | not_validated | 46 |
| kalman_ll_s7 | interpolated | validated | 184 |
| sba | anchor | not_checked | 60 |
| sba | anchor | not_validated | 17 |
| sba | anchor | validated | 43 |
| sba | interpolated | not_checked | 230 |
| sba | interpolated | not_validated | 94 |
| sba | interpolated | validated | 136 |

## Limits

- One 500-series sample from three stores; recorded sales understate demand during stockouts.
- Test windows overlap (review offsets every 7 days), so they are not independent.
- Lead times are taken as fixed; supplier lead-time variability is not modelled.

