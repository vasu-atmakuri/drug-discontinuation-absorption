#!/bin/bash
# Drug discontinuation and recall absorption study: full pipeline.
# Inputs: data/raw/sdud_state (reduced SDUD state files), data/inputs (MDRP records, molecule keys, recall cohort, openFDA).
# Steps run in order. Each writes results/<name>.json and results/log_<step>.txt; intermediate files go to data/derived.
set -e
cd "$(dirname "$0")"; mkdir -p ../results ../data/derived/discontinuation; export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
run(){ echo "== $1"; python3 -u "$1" > "../results/log_${1%.py}.txt" 2>&1; }
run 00_load_state.py         # SDUD state csv.gz -> data/derived/sdud_state_parquet
run 10_panel.py              # discontinuation forecast panel (product x origin)
run 11_true_exit.py          # true exits vs NDC replacements
run 12_predict.py            # year-ahead, labeler-grouped, lead time
run 13_score_panel_2026.py   # features at 2026Q1
run 14_prospective.py        # FDA 2026 notices and MDRP 2026 terminations
run 15_fda_sensitivity.py    # stability of the FDA prospective result
run 16_attrs.py             # strength and release form from MDRP names
run 20_exit_panel.py         # state panel for exits
run 21_exit_absorb.py        # main absorption, event study
python3 -u 22_exit_variant_panels.py ing     > ../results/log_22_ing.txt 2>&1
python3 -u 22_exit_variant_panels.py placebo > ../results/log_22_placebo.txt 2>&1
python3 -u 22_exit_variant_panels.py eff     > ../results/log_22_eff.txt 2>&1
run 23_exit_variants.py      # effective date, ingredient level, long-horizon placebo
run 24_exit_inference.py     # permutation, true-exit thresholds
run 25_exit_heterogeneity.py # price, substitutes (correlational)
run 26_market_index.py       # predicted exit exposure vs state-market loss
run 30_recall_panel.py       # recall event-molecules (em.csv) and state panel
run 31_recall_panel_v2.py    # adds ingredient and class totals
run 32_recall_absorb.py      # recall absorption, same estimator
run 33_compare.py            # exit minus recall; state heterogeneity
run 34_followup.py           # split-half state reliability; recall market size
run 35_validation.py         # subgroup placebos, brand-generic difference, recall small markets, class level, data facts
run 36_mechanism.py          # who replaces the loss; price response
run 37_medicare_partd.py      # second payer: Medicare Part D reduced form and placebo
run 43_planned_vs_sudden.py   # timing of replacement, units, descriptives, early-warning reach
run 44_robustness_checks.py      # recall long window, suppression bounds, formal contrasts, clustering, volume-weighted warning
run 45_common_window.py      # exits and recalls on one common window (baseline -8..-5)
run 46_recall_short_baseline.py # recalls, short baseline on the common-window sample
run 47_identification_checks.py # lead distribution, warning on non-declining products, attrition, balance, denominators
run 48_baseline_and_control_checks.py # controls one at a time, early-window absorption, attrition with units, baselines on identical cells
run 49_data_coverage_checks.py    # SDUD coverage by quarter, event quarter ranges
run 40_collect.py            # results tables
run 41_figures.py            # figures 2 and 4
run 42_paper_figures.py      # figures 1, 3 and 5
