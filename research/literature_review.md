# Literature review

This review covers the research behind Inventra's forecasting, evaluation, inventory and vision
components. Its aim is to justify which methods we build, which we exclude, and what we still
have to find out by experiment.

Companion documents:

- [model_comparison.md](model_comparison.md): method comparisons, the Kalman filter study design,
  and include/exclude decisions.
- [inventory_optimization.md](inventory_optimization.md): from forecasts to orders, and censoring.
- [evaluation_methodology.md](evaluation_methodology.md): backtesting, metrics and leakage rules.
- [references.bib](references.bib): full citations. Keys are shown in square brackets below.

## How to read this review

**What a paper reports and what we will test are always kept separate.** "The paper reports"
describes the authors' own data and experiments. "For Inventra" is our interpretation.
"We will test" is a hypothesis for our backtests, not a result. This review contains no Inventra
results; those will come from Steps 2 onwards.

**Verification level.** Every bibliographic record (title, authors, year, venue, DOI or link) was
checked on 2026-12-01 against Crossref, arXiv or the official publisher or project page. The
depth to which each source's content was checked varies, and each entry is labelled:

- **[A]**: the abstract, or the official documentation page, was read during this review. The
  summary is grounded in it.
- **[B]**: the full text and abstract were not accessible during this review. The summary
  describes the method as it is standardly presented (for example in FPP3 or later papers that
  build on it). Specific numbers or claims from these sources must be checked against the full
  text before we rely on them.

No benchmark figure from any paper is restated unless it appears in material we read, and then
it is attributed to that paper.

## Our data and constraints (context for every entry)

These facts were measured in Step 1; see [docs/data-card.md](../docs/data-card.md).

- **Data:** the M5 Walmart data, daily unit sales by item and store. The full file has 30,490
  series over 1,941 days.
- **Our panel:** 500 series from three stores (CA_1, TX_1, WI_1), sampled with equal allocation
  per store × category × demand-pattern stratum. The sample is therefore deliberately rich in
  intermittent (143), lumpy (140) and erratic (108) series, alongside smooth (109).
- **No inventory data.** Stockouts are only inferred, by a heuristic flag (8.17% of panel rows).
  Prices are weekly, and some weeks are missing (18.44% of rows have no price; most of these
  are before launch).
- **Hardware:** a MacBook with an M2 Pro and 8 GB of RAM. There is no local GPU suitable for
  SAM 3.

---

## 1. Retail forecasting and the M5 competition

### M5 accuracy competition [makridakis2022m5accuracy] [A]

- **Problem and motivation:** to advance forecasting practice by benchmarking methods on a large,
  real, hierarchical retail dataset.
- **Methodology:** an open competition to forecast Walmart unit sales. The paper reports 42,840
  hierarchical series, with 30,490 point forecasts required at the lowest (item × store) level,
  which are aggregated upwards.
- **Assumptions and limits:** results are specific to the competition's horizon, error measure
  and the full hierarchy. Winning entries were tuned heavily for that scoring rule.
- **Relevant to Inventra:** it is the reference point for our dataset. It shows that the M5 data
  is a credible test bed for both classical and machine learning methods.
- **Implementable:** we use the same data and a 28-day horizon. We do not reproduce the full
  hierarchy or its weighted error measure. Our task is item × store replenishment, and our
  sample is not population-weighted.

### M5 uncertainty competition [makridakis2022m5uncertainty] [A]

- **Problem:** the companion track, judging forecasts of the whole distribution of future sales.
- **Methodology:** the paper reports that entrants submitted nine quantiles (0.005, 0.025, 0.165,
  0.25, 0.5, 0.75, 0.835, 0.975 and 0.995) for the same 42,840 series.
- **Relevant to Inventra:** replenishment needs upper quantiles of demand, not just a mean. This
  track is the closest published benchmark for probabilistic retail forecasts.
- **Implementable:** quantile forecasts scored with pinball loss and interval coverage (see
  evaluation_methodology.md). We will pick quantiles that match our service-level scenarios
  rather than copy the nine.

### Forecasting with trees [januschowski2022trees] [A]

- **Problem:** to explain why gradient-boosted tree methods dominated M5.
- **Methodology:** an analysis of the competition results and of the properties of tree methods.
- **The paper reports:** tree-based approaches were prevalent among top M5 entries and
  out-shone other solutions, including deep learning. The winners of both tracks relied heavily
  on them. The authors contrast this with the M4 competition and the wider literature.
- **Relevant to Inventra:** this is evidence for a global LightGBM model as our main machine
  learning candidate. It is not proof that LightGBM will beat simpler methods on our 500-series,
  intermittent-heavy sample.
- **We will test:** whether LightGBM beats the seasonal-naive and intermittent-demand baselines
  in each demand segment, especially intermittent and lumpy series.

### Forecasting: theory and practice [petropoulos2022forecasting] [B]

- **What it is:** a large, encyclopedic review of forecasting methods and applications by many
  authors.
- **Use:** background and cross-checking only. We cite specific primary papers for each claim.

### Forecasting: Principles and Practice, 3rd edition [hyndman2021fpp3] [A]

- **What it is:** an open textbook. We read the chapters on accuracy measures, exponential
  smoothing and practical issues (count data).
- **Relevant to Inventra:** it provides standard definitions of MASE and RMSSE (scaled by an
  in-sample seasonal naive), the quantile (pinball) score, the Winkler score and CRPS. It also
  notes that Croston's method does not properly respect the count nature of the data.
- **Implementable:** our metric definitions follow its formulas (see evaluation_methodology.md).

---

## 2. Global versus local (per-series) models

### Locality and globality [monteromanso2021locality] [A]

- **Problem:** when should one model fitted across all series (global) be preferred to one model
  per series (local)?
- **Methodology:** a theoretical analysis with generalisation bounds, plus experiments.
- **The paper reports:**
  - global methods are not more restrictive than local ones: both can produce the same forecasts
    without assuming the series are similar;
  - the complexity of local methods grows with the number of series, while that of global
    methods stays constant, so on large sets a global model can be quite complex and still
    generalise well.
- **Relevant to Inventra:** this supports one global LightGBM model across our 500 series rather
  than 500 separate models.
- **Limits:** the bounds are general. They do not say which features or model class will work
  on intermittent retail data.
- **We will test:** global LightGBM against local methods (seasonal naive, Croston family,
  per-series Kalman) under identical backtests.

---

## 3. Intermittent demand

### Croston's method [croston1972forecasting] [A]

- **Problem:** exponential smoothing on intermittent demand leads to inappropriate stock levels.
- **Methodology:** smooth the size of non-zero demands and the interval between them separately,
  each updated only when a demand occurs. The forecast of the mean demand rate is size ÷ interval.
- **The paper reports:** that safety-stock rules also need adjusting for intermittent demand.
- **Assumptions and limits:**
  - demand occurrences and sizes are treated as independent;
  - the estimate does not change during periods with no demand, so it never decays for an
    obsolete item;
  - later work showed it is biased (see SBA below);
  - it gives a mean rate, not a distribution.
- **Implementable:** yes. It is cheap, per series, and has one or two smoothing parameters.

### SBA: correcting Croston's bias [syntetos2005accuracy] [A]

- **Problem:** the accuracy of intermittent-demand estimates.
- **The paper reports:**
  - a comparison of a 13-period simple moving average, simple exponential smoothing, Croston's
    method and the authors' Croston-based method on 3,000 automotive series;
  - the authors' method performed best out of sample;
  - mean signed error and relative geometric RMSE are discussed as suitable measures for
    intermittent demand.
- **Method (standard presentation):** the Syntetos–Boylan approximation (SBA) multiplies
  Croston's estimate by (1 − α/2), where α is the smoothing constant for the intervals, to
  remove its bias.
- **Relevant to Inventra:** SBA is a required baseline for intermittent and lumpy series.
- **Limits:** the data were automotive spare parts, not retail groceries or household goods.

### Categorising demand patterns [syntetos2005categorization] [A]

- **Problem:** inventory software often categorises demand patterns arbitrarily. Instead,
  categories should be derived from regions where each forecasting method performs better.
- **The paper reports:**
  - a theoretical mean-squared-error comparison of exponential smoothing, Croston and SBA;
  - categorisation rules expressed in terms of the average inter-demand interval (ADI) and the
    squared coefficient of variation of demand sizes (CV²);
  - testing on 3,000 automotive series.
- **Cut-offs:** our Step 1 profiling uses ADI = 1.32 and CV² = 0.49, the values widely cited for
  this scheme, to label series smooth, erratic, intermittent or lumpy. The exact cut-off
  derivation should be checked against the full text **[B for the cut-off values]**.
- **Relevant to Inventra:** this is the basis of our demand segments and of reporting results by
  segment.
- **Caveat:** the scheme was derived to choose between exponential smoothing, Croston and SBA,
  not to segment for machine learning models. We use it as a descriptive segmentation.

### TSB: linking forecasting to obsolescence [teunter2011intermittent] [B]

- **Problem:** Croston-type estimates do not decline when an item stops selling. This risks
  obsolete stock.
- **Method (standard presentation):** the Teunter–Syntetos–Babai (TSB) method smooths the
  probability that demand occurs, updated every period (upwards after a demand, downwards after
  a zero), and the demand size, updated only on demand periods. The forecast is probability ×
  size.
- **Relevant to Inventra:** our panel contains series that stop selling, and our stockout flag
  cannot always tell delisting from stockout. TSB's decaying forecast matters for both.
- **Implementable:** yes, per series, with two smoothing parameters.

### Simple parametric methods versus bootstrapping [syntetos2015bootstrapping] [B]

- **Scope (title and venue verified):** compares simple parametric approaches with bootstrapping
  for intermittent demand, judged on inventory performance.
- **Use:** background for how to derive lead-time demand distributions for intermittent items
  (see inventory_optimization.md). Specific findings must be checked against the full text
  before we cite them.

### State-space count models for slow movers [snyder2012intermittent] [B]

- **Problem (standard presentation):** forecasting slow-moving inventory with models that respect
  counts.
- **Method:** dynamic state-space models with count distributions (for example Poisson or
  negative binomial), compared with Croston-type methods.
- **Relevant to Inventra:** this is the principled alternative to a Gaussian Kalman filter for
  intermittent series (see section 4). We cite it as motivation only until the full text is
  checked.

---

## 4. State-space models and the Kalman filter

### The Kalman filter [kalman1960new] [B]

- **What it is:** the original recursive solution to linear filtering and prediction for linear
  Gaussian state-space models.
- **How it works:** each step predicts the state, then updates it with the new observation,
  weighted by the Kalman gain, which depends on the process and observation noise variances.

### Structural time series [harvey1990forecasting] [B] and state-space methods [durbin2012time] [B]

- **What they are:** the standard references for structural (unobserved-components) models,
  estimated with the Kalman filter.
- **Models relevant to us (standard presentations):**
  - **Local level:** the observation is y_t = μ_t + ε_t with ε_t ~ N(0, σ²_ε), and the level
    follows μ_{t+1} = μ_t + η_t with η_t ~ N(0, σ²_η). The signal-to-noise ratio
    q = σ²_η / σ²_ε controls how quickly the level reacts. In steady state, the filtered level
    behaves like simple exponential smoothing, with the smoothing weight set by q.
  - **Local linear trend:** adds a stochastic slope to the level.
  - **Seasonal components:** for example a 7-day pattern, added as extra states.
  - **Estimation:** variances are estimated by maximum likelihood, using the prediction-error
    decomposition that the filter provides.
  - **Missing observations:** the filter handles them by skipping the update step. This is
    directly useful to us: days masked as probable stockouts can be treated as missing instead
    of as zero demand.
- **Assumptions and limits:**
  - linear and Gaussian, so forecasts can be negative and intervals are symmetric;
  - this is a poor fit to sparse, non-negative counts;
  - promotions and price changes need explicit regressors;
  - the Gaussian likelihood is distorted by many zeros.

### Exponential smoothing in state-space form [hyndman2002state] [B], [hyndman2008forecasting] [B]

- **What it is:** "innovations" (single-source-of-error) state-space forms of exponential
  smoothing, giving likelihoods and prediction intervals for ETS models.
- **Relevant to Inventra:** these explain how a local-level Kalman filter relates to simple
  exponential smoothing and to Croston-type methods. That matters because the Kalman filter's
  added value over simple exponential smoothing must be shown, not assumed.

### What this means for Inventra

These points are our interpretation, not published findings.

- A local-level Kalman filter is a reasonable, interpretable per-series baseline for smooth and
  erratic series. It also gives a principled way to skip masked days and an explicit uncertainty
  estimate.
- For intermittent and lumpy series, its Gaussian assumptions are a known mismatch. We will
  report its results per segment, and compare it against Croston, SBA and TSB rather than
  assume it competes.
- The local linear trend model is only justified if our series show persistent trends over
  28-day horizons. Most retail series at this level are dominated by weekly seasonality and
  noise. We will test this rather than assume it (model_comparison.md, section 4).

---

## 5. Machine learning forecasters

### LightGBM [ke2017lightgbm] [A, title and proceedings page]

- **What it is:** a gradient-boosted decision tree library. Its NeurIPS paper introduced
  gradient-based one-side sampling and exclusive feature bundling for efficiency (standard
  presentation).
- **Official documentation [lightgbm2025docs] [A]:** lists regression objectives including L2,
  L1, Huber, Poisson, quantile, gamma and Tweedie.
- **Relevant to Inventra:** a Poisson or Tweedie objective suits non-negative counts. The quantile
  objective gives direct quantile forecasts for safety stock. LightGBM is memory-efficient
  enough for about 1 million panel rows on 8 GB.
- **Limits:**
  - it needs leakage-safe feature engineering (lags and rolling statistics built only from data
    before each forecast origin);
  - multi-step forecasting needs either a model per horizon or recursive forecasting;
  - separate quantile models can cross (for example, a 0.9 forecast below the 0.8 forecast).

### DeepAR [salinas2020deepar] [A]

- **Problem:** producing probabilistic forecasts for many related series.
- **Methodology:** an autoregressive recurrent neural network trained globally on many series,
  with a likelihood suited to the data (count likelihoods are discussed for demand data,
  standard presentation).
- **The paper reports:** more accurate forecasts than state-of-the-art methods on several
  real-world datasets, with little manual work.
- **Assumptions and limits:**
  - it benefits from many related series;
  - it needs a deep learning stack (PyTorch or MXNet via GluonTS), so training and tuning cost
    more than tree models;
  - M5 evidence [januschowski2022trees] suggests tree methods out-shone deep learning there.
- **Relevant to Inventra:** see the include/exclude decision in model_comparison.md. It is
  optional and deferred, and is only run if the core plan is complete and its cost is justified.

---

## 6. Probabilistic forecasting, scoring and calibration

### Strictly proper scoring rules [gneiting2007strictly] [A]

- **The paper reports:**
  - proper scoring rules reward honest probabilistic forecasts;
  - the continuous ranked probability score (CRPS) generalises the absolute error;
  - it reviews the logarithmic, quadratic and energy scores, among others.
- **Relevant to Inventra:** we score quantile forecasts with pinball loss. Averaged over many
  quantiles, pinball loss approximates CRPS [hyndman2021fpp3]. This rewards forecasts that are
  both accurate and well spread.

### Calibration and sharpness [gneiting2007probabilistic] [A]

- **The paper reports:** a diagnostic paradigm of maximising sharpness subject to calibration,
  with tools such as probability integral transform (PIT) histograms, marginal calibration plots
  and sharpness diagrams.
- **Relevant to Inventra:** safety stock depends on upper quantiles being calibrated. We will
  check interval coverage and a PIT-style check per segment, not just average pinball loss.

### Evaluating count forecasts in retail [kolassa2016evaluating] [B]

- **Standard presentation:**
  - point accuracy measures can mislead for retail count data; for example, the forecast that
    minimises mean absolute error is the median, which is zero for very intermittent series;
  - predictive distributions should be evaluated with proper scoring rules.
- **Relevant to Inventra:** this is why we pair point metrics with distributional ones, and why
  WAPE alone must not decide model choice for intermittent series.

### Conformalized quantile regression [romano2019conformalized] [A, title and proceedings page], [angelopoulos2021gentle] [A, title]

- **Method (standard presentation):** fit quantile regression, then widen or shrink the interval
  using residuals on a held-out calibration set. This gives finite-sample coverage under
  exchangeability.
- **Limits for us:** time series are not exchangeable, so the guarantee does not hold exactly.
  Calibrating on earlier rolling folds is a practical approximation that we must test, not
  claim.
- **Relevant to Inventra:** a candidate fix if LightGBM's raw quantiles turn out to be
  miscalibrated.

---

## 7. From forecasts to inventory decisions

### Inventory policies [silver2016inventory] [B]

- **What it is:** a standard textbook on (s, Q), (R, S) and (s, S)-type policies, safety stock,
  and service measures (cycle service level and fill rate). It is the reference for our policy
  formulas (inventory_optimization.md).

### Forecasting uncertainty in inventory models [prak2019general] [A]

- **The paper reports:**
  - substituting estimated parameters directly into inventory models, as if the demand
    distribution were known, leads to insufficient safety stocks and low service;
  - the authors model estimation error to obtain a predictive lead-time demand distribution;
  - for mean-stationary demand estimated from ten observations, typical relative savings were
    10–30%, and larger with fewer observations, costlier backorders or longer lead times.
- **Relevant to Inventra:** our safety stock should come from predictive quantiles that include
  forecast error (as backtests measure it), not from a plug-in standard deviation.

### Censored demand [huh2011adaptive] [A]

- **The paper reports:**
  - an adaptive, data-driven newsvendor policy for when only sales (censored demand) are
    observed, using the Kaplan–Meier estimator;
  - convergence results for discrete demand;
  - robustness in experiments.
- **Relevant to Inventra:** this confirms that censoring biases naive estimates and needs
  explicit treatment. Our setting differs: we have no stock records, so we cannot know which
  days were censored. We mask inferred stockouts instead (see inventory_optimization.md).

---

## 8. Explainability (SHAP)

### SHAP [lundberg2017unified] [A, title and proceedings page]

- **Method (standard presentation):** SHAP unifies additive feature-attribution methods around
  Shapley values from game theory, and argues they are the unique additive attribution with
  local accuracy, missingness and consistency.

### TreeSHAP [lundberg2020local] [B], shap documentation [shap2025docs] [A]

- **What it is:** exact, polynomial-time SHAP values for tree ensembles (standard presentation).
- **Official documentation [A]:** `TreeExplainer` exposes a `feature_perturbation` option with
  values `"interventional"`, `"tree_path_dependent"` or `"auto"`. These embody different
  assumptions about feature dependence.
- **Limits that matter for Inventra:**
  - SHAP explains the model, not causes in the world.
  - Correlated lag and rolling features can share or swap credit.
  - The values depend on the perturbation choice and on the background data.
  - A quantile model's explanation applies to that quantile only.
  - Explaining many rows has a cost, so we explain samples or individual products.
- **Implementable:** product-level driver charts beside the forecast and its interval, with the
  wording "the model relied on…", never "demand was caused by…".

---

## 9. Computer vision for stock-taking

### Segment Anything [kirillov2023segment] [B]

- **What it is (standard presentation):** a promptable segmentation model that takes points,
  boxes or masks, trained on a very large mask dataset. It is the predecessor of SAM 3.

### SAM 3: Segment Anything with Concepts [carion2025sam3] [A], with the official repository and project page [sam3repo] [A]

- **The paper reports:**
  - one model that detects, segments and tracks objects in images and videos from concept
    prompts (short noun phrases, image exemplars, or both);
  - this task is defined as promptable concept segmentation, and returns masks and identities
    for all matching instances;
  - a detector and a memory-based tracker sharing one backbone, with a presence head that
    decouples recognition from localisation;
  - a data engine with 4 million unique concept labels, and a new benchmark (SA-Co);
  - about double the accuracy of existing systems on image and video promptable concept
    segmentation.
- **Official repository (read 2026-12-01):**
  - inference requires a CUDA GPU (CUDA 12.6 or higher), Python 3.12 or higher and PyTorch 2.7
    or higher;
  - checkpoints are gated on Hugging Face and need an access request;
  - the code is under the "SAM License" (last updated 19 November 2025), whose terms we must
    read before any deployment;
  - a SAM 3.1 checkpoint suite was released on 27 March 2026.
- **Limits for stock-taking (our analysis):**
  - segmenting "a cereal box" is not identifying the SKU, because variants and sizes look alike;
  - a visible instance is not one unit of total stock, because items can be stacked, behind
    others or in back storage;
  - occlusion, glare and crowding cause merged or split instances;
  - the model runs on a cloud GPU (cost and cold-start delay), not on the Mac.
- **Implementable:** an image-only demo where SAM 3 proposes masks and a visible count. The user
  links the product and confirms or corrects the count, and the confirmed count is the source of
  truth. Its evaluation is our own measurement on a small labelled set (evaluation_methodology.md).

---

## Synthesis

### 1. What the literature tells us

- Global gradient-boosted trees were the strongest family in M5 [januschowski2022trees], and
  global models have sound theoretical footing for large groups of series
  [monteromanso2021locality]. Neither guarantees an advantage on a small, intermittent-heavy
  sample.
- Intermittent demand needs dedicated methods and measures. Croston is biased; SBA corrects that
  bias; TSB handles obsolescence; ADI/CV² segments are a standard way to organise these choices
  [croston1972forecasting; syntetos2005accuracy; syntetos2005categorization; teunter2011intermittent].
- Retail replenishment needs calibrated quantiles, not point forecasts. Proper scoring rules and
  calibration checks are the right tools [gneiting2007strictly; gneiting2007probabilistic;
  makridakis2022m5uncertainty].
- Plug-in safety stock understates risk; predictive distributions that include estimation error
  do better [prak2019general]. Censored sales bias naive estimates [huh2011adaptive].
- Kalman and state-space models are interpretable and handle missing days, but their Gaussian
  form is a poor fit for sparse counts. Count state-space models exist as the principled
  alternative [harvey1990forecasting; durbin2012time; snyder2012intermittent].
- SHAP explains models, not causes. SAM 3 segments concepts but does not identify SKUs or count
  hidden stock [lundberg2017unified; carion2025sam3].

### 2. Methods appropriate for Inventra

- Naive and seasonal naive (7-day), as benchmarks.
- Croston, SBA and TSB.
- A Kalman filter (local level, with a weekly-seasonal variant and a local-linear-trend variant
  tested) as its own model family.
- A global LightGBM model (Poisson or Tweedie for points, quantile objective for quantiles), with
  optional conformal calibration.
- An order-up-to policy driven by quantiles of lead-time-plus-review-period demand, plus a
  reorder-point variant.
- TreeSHAP explanations.
- SAM 3 image-only, human-in-the-loop counting.

### 3. Methods excluded, and why

- **DeepAR, deferred (optional):** it adds a deep learning stack and tuning cost. The M5
  evidence favoured tree methods, and our 500-series sample is small for deep global models. It
  is only run if the core plan is finished.
- **Reproducing the M5 hierarchy and its weighted error measure:** not our decision problem
  (item × store replenishment).
- **Copying M5 winning ensembles:** heavy tuning for one scoring rule, with high complexity and
  little explanatory value.
- **Per-series ARIMA and Prophet:** they overlap with the seasonal-naive and Kalman
  per-series baselines without addressing intermittency.
- **Video tracking in SAM 3:** out of scope until image counting works.

### 4. Recommended ML architecture

The pipeline runs in this order:

1. Leakage-safe feature builder, using data before each forecast origin only, with
   availability masks applied.
2. Model zoo: benchmarks, the Croston family, the Kalman filter and global LightGBM.
3. Per-horizon quantile forecasts.
4. Calibration on earlier folds.
5. Lead-time-plus-review demand distribution.
6. Order-up-to and reorder-point policy.
7. Simulation, labelled as simulated.
8. Explanation, using SHAP for LightGBM and state decompositions for the Kalman filter.

Details are in model_comparison.md, section 6.

### 5. Evaluation methodology

- Six rolling origins (days 1773, 1801, 1829, 1857, 1885 and 1913), each followed by a 28-day
  horizon. Each fold trains only on days up to its origin.
- Demand segments are recomputed per fold from that fold's training data.
- Unavailable days are masked.
- Point metrics: WAPE, MASE and bias. Probabilistic metrics: pinball loss and coverage.
- Inventory metrics are reported separately.

Details are in evaluation_methodology.md.

### 6. Unresolved research questions (to be answered by our experiments)

1. Does global LightGBM beat SBA or TSB on intermittent and lumpy series in our sample, or only
   on smooth and erratic ones?
2. Does a Kalman local-level filter add anything over simple exponential smoothing and seasonal
   naive once its noise variances are estimated? Does treating masked days as missing improve
   it?
3. Are LightGBM's quantiles calibrated per segment, or do they need conformal adjustment on
   earlier folds?
4. How should daily quantiles be aggregated into a lead-time demand quantile (sample paths,
   models fitted on cumulative demand directly, or parametric aggregation)?
5. How sensitive are model rankings and safety stock to the stockout-flag settings?
6. How often do segments change between folds, and does per-fold segmentation change the
   conclusions?
7. For SAM 3, what count error and correction rate do we see on controlled shelf photos?
