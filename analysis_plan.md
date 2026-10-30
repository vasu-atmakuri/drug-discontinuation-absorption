# Analysis plan and status of each analysis (written 27 Oct 2026)

**Honesty statement.** This plan was written after exploratory analysis on the same data. No analysis below was pre-registered, and every result in the paper is exploratory or post hoc in the strict sense. The plan fixes definitions, estimators and the reporting set so that the final pipeline (`run_all.sh`) regenerates every reported number. Analyses that were tried and failed are listed and reported, not dropped.

## Questions
- **RQ1.** Can public data predict which drug products will be discontinued within a year?
- **RQ2.** When a supplier truly exits, how much of the lost Medicaid dispensing do remaining suppliers replace, and how fast?
- **RQ3.** Are sudden supply losses (FDA recalls) absorbed differently from anticipated ones (discontinuations)?

## Definitions
- **Discontinuation (recording quarter; "announcement" in this plan):** the first Medicaid Drug Rebate Program (MDRP) quarter whose record carries a termination date. The effective termination quarter (the date itself) is a robustness check.
- **True exit:** the labeler's other NDCs of the same molecule and unit form replace less than 25% of the product's baseline in the four quarters after the announcement. Thresholds of 10% and 50% are robustness checks.
- **Forecast origin q:**
  - Eligible products: at least 100 Rx per quarter over q-4..q-1, at least 2 years of history, not announced before q, non-repackager, and with a molecule key.
  - Label: true exit announced in q+1..q+4.
  - Features: use data through q-1 only.
- **Absorption cell:** event-molecule × state.
  - Baseline: A-8..A-5 for exits (before the wind-down); t-4..t-1 for recalls.
  - Outcome: quarters 1 and 2 after the event. Four-quarter horizon as robustness.
- **Unreplaced fraction:** within-event 2SLS of the change in molecule dispensing on the change in the shocked product's dispensing (both as shares of baseline molecule volume).
  - Instrument: the state's baseline share × the leave-one-state-out national depth.
  - Weights: baseline molecule volume.
  - CIs: event bootstrap (500 draws); state-cluster bootstrap as robustness.

## Prediction protocol
- **Model:** gradient-boosted trees (300 iterations, learning rate 0.05, 15 leaves, at least 50 per leaf, L2 1.0, random_state 0). Logistic regression as an alternative.
- **Baselines:** trend only; product features; market and labeler only; without price features.
- **Primary evaluation:** rolling year-ahead, test years 2018–2024. Training uses only origins whose 4-quarter label window closed before the test year.
- **Metrics:** AUC, AP, precision in the top 1% and 5%, calibration by decile. CIs resample labelers.
- **Secondary evaluations:** labeler-grouped 5-fold CV; lead time (next quarter vs 2–4 quarters ahead).
- **Prospective test:** train on all labeled origins, score products active at 2026Q1. Outcomes, none used in training: FDA "To Be Discontinued" notices first posted in 2026, and MDRP termination records first appearing in 2026Q1–Q2.

## Absorption reporting set
- **Exits:**
  - main; four quarters; state clusters; full-depth instrument; unweighted
  - market size split (1,562 Rx per quarter = median)
  - event study k = -4..4
  - effective date; ingredient level (all dosage forms)
  - long-horizon placebo (exposure to the real exit, window A-16..A-6)
  - permutation (500 within-event shuffles of state shares; reduced form)
  - true-exit thresholds 10% and 50%
- **Recalls (Paper 1 cohort, same estimator):** main; full-depth instrument; four quarters; state clusters; ingredient level; unweighted; pre-trend (late vs early baseline); event study.

## Reported as correlations or failures (not claims)
- **Price gradient** (high-price exits less replaced): fails the long-horizon placebo for high-price exits.
- **Exact-substitute gradient:** correlational.
- **State-specific absorption differences:** not distinguishable from chance (permutation p = 0.72; recall data).
- **Cell-level failure prediction:** placebo failure rate equals or exceeds the recall rate.
- **Market-level early-warning index:** predicted exit exposure does not predict state-market loss.
- **Extra product features** (strength, release type, exact substitutes, generic age, labeler portfolio): no gain.
- **Recall failure cases** (single-supplier markets, brands, Class I): not identified under the LOO instrument.

## Analyses added after this plan (post hoc), with their steps
- Split-half reliability of state differences; recall results by market size (step 34).
- Subgroup placebos and pre-trends (brand, generic, small and large markets); brand minus generic; recall small-market pre-trend; class-level recall absorption; data facts (step 35).
- Who replaces the loss (incumbents, state entrants, new entrants, the shocked labeler's other NDCs) and price response (step 36).
- Medicare Part D reduced form and placebo (step 37).
- Timing of replacement by quarter, unreplaced share in units dispensed, event descriptives, share of exiting volume flagged by the early warning (step 43).

## Paper framing (decided 27 Oct 2026)
The paper compares planned (discontinuation) and sudden (recall) supply loss. Results that do not hold are reported in one robustness paragraph.
