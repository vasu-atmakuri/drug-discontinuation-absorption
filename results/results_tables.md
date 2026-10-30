# Drug discontinuation and absorption study: result tables (written by 40_collect.py)


## Discontinuations
| Specification | Unreplaced [95% CI] | First stage | F | Reduced form [95% CI] | Cells | Events |
|---|---|---|---|---|---|---|
| main | 0.095 [0.025, 0.169] | -0.954 | 3395.9 | -0.09 [-0.163, -0.024] | 90725 | 2357 |
| four_quarters | 0.069 [0.003, 0.144] | -0.999 | 8114.7 | -0.069 [-0.145, -0.003] | 90695 | 2357 |
| state_clusters | 0.095 [0.02, 0.157] | -0.954 | 5712.5 | -0.09 [-0.147, -0.019] | 90725 | 2357 |
| full_depth_instrument | 0.104 [0.037, 0.177] | -0.966 | 3054.6 | -0.1 [-0.175, -0.037] | 90755 | 2361 |
| unweighted | 0.102 [0.042, 0.16] | -0.966 | 24657.8 | -0.098 [-0.155, -0.04] | 90725 | 2357 |
| markets_below_1562 | 0.135 [0.063, 0.208] | -0.973 | 21902.7 | -0.131 [-0.202, -0.062] | 45410 | 2176 |
| markets_at_or_above_1562 | 0.09 [0.007, 0.16] | -0.955 | 3109.7 | -0.086 [-0.156, -0.007] | 44698 | 1570 |

## Recalls
| Specification | Unreplaced [95% CI] | First stage | F | Reduced form [95% CI] | Cells | Events |
|---|---|---|---|---|---|---|
| main | 0.035 [-0.105, 0.133] | -0.82 | 301.6 | -0.029 [-0.113, 0.081] | 50094 | 1267 |
| full_depth_instrument | 0.153 [0.082, 0.226] | -0.965 | 918.5 | -0.148 [-0.215, -0.081] | 50098 | 1268 |
| four_quarters | -0.03 [-0.195, 0.081] | -0.868 | 246.0 | 0.026 [-0.074, 0.147] | 47212 | 1195 |
| state_clusters | 0.035 [-0.056, 0.127] | -0.82 | 540.4 | -0.029 [-0.109, 0.045] | 50094 | 1267 |
| ingredient_all_forms | 0.045 [-0.13, 0.169] | -0.811 | 301.8 | -0.037 [-0.143, 0.092] | 50109 | 1267 |
| unweighted | 0.163 [0.002, 0.305] | -0.828 | 550.7 | -0.135 [-0.261, -0.002] | 50094 | 1267 |

## exit_variants
| Specification | Unreplaced [95% CI] | First stage | F | Reduced form [95% CI] | Cells | Events |
|---|---|---|---|---|---|---|
| eff / main | 0.101 [0.016, 0.214] | -0.988 | 15539.0 | -0.1 [-0.21, -0.015] | 108185 | 2723 |
| eff / high_price | 0.161 [0.067, 0.352] | -0.994 | 112044.9 | -0.16 [-0.349, -0.067] | 43557 | 1115 |
| eff / low_price | 0.058 [-0.063, 0.193] | -0.997 | 277223.4 | -0.057 [-0.193, 0.062] | 41082 | 1024 |
| ing / main | 0.094 [0.028, 0.168] | -0.955 | 3419.0 | -0.09 [-0.163, -0.027] | 93333 | 2416 |
| ing / high_price | 0.181 [0.106, 0.317] | -0.937 | 1540.4 | -0.17 [-0.311, -0.097] | 39618 | 1039 |
| ing / low_price | -0.032 [-0.143, 0.078] | -0.993 | 9892.3 | 0.031 [-0.078, 0.141] | 35702 | 910 |
| ingredient_all_forms / main | 0.092 [0.02, 0.178] | -0.955 | 3659.4 | -0.088 [-0.173, -0.02] | 93382 | 2417 |
| ingredient_all_forms / high_price | 0.168 [0.081, 0.329] | -0.941 | 1678.6 | -0.158 [-0.324, -0.075] | 39629 | 1039 |
| ingredient_all_forms / low_price | -0.032 [-0.155, 0.083] | -0.991 | 8478.7 | 0.032 [-0.082, 0.154] | 35720 | 910 |

placebo_real_exposure: {"all": {"est": -0.03, "ci": [-0.127, 0.061], "cells": 61584, "events": 1571}, "high_price": {"est": -0.136, "ci": [-0.296, 0.011], "cells": 24234, "events": 629}, "low_price": {"est": 0.016, "ci": [-0.145, 0.241], "cells": 22851, "events": 568}}

## exit_inference
| Specification | Unreplaced [95% CI] | First stage | F | Reduced form [95% CI] | Cells | Events |
|---|---|---|---|---|---|---|
| threshold_0.1 / main | 0.096 [0.022, 0.177] | -0.954 | 3401.2 | -0.092 [-0.171, -0.022] | 89074 | 2311 |
| threshold_0.1 / high_price | 0.18 [0.108, 0.318] | -0.936 | 1626.7 | -0.169 [-0.307, -0.099] | 38198 | 1003 |
| threshold_0.1 / low_price | -0.038 [-0.158, 0.09] | -0.993 | 8143.7 | 0.038 [-0.09, 0.158] | 34059 | 869 |
| threshold_0.5 / main | 0.094 [0.024, 0.163] | -0.955 | 3533.2 | -0.09 [-0.156, -0.024] | 92909 | 2411 |
| threshold_0.5 / high_price | 0.18 [0.113, 0.3] | -0.937 | 1510.6 | -0.169 [-0.29, -0.107] | 39475 | 1042 |
| threshold_0.5 / low_price | -0.027 [-0.137, 0.07] | -0.993 | 10761.3 | 0.026 [-0.069, 0.136] | 35503 | 903 |

reduced_form_molecule: {"observed": -0.086, "p": 0.0}

first_stage_product: {"observed": -0.96, "p": 0.0}

rf_difference_high_minus_low_price: {"observed": -0.203, "p": 0.0}

## exit_heterogeneity
| Specification | Unreplaced [95% CI] | First stage | F | Reduced form [95% CI] | Cells | Events |
|---|---|---|---|---|---|---|
| price_low_tercile | -0.002 [-0.154, 0.122] | -1.003 | 6717.3 | 0.002 [-0.121, 0.154] | 25800 | 651 |
| price_mid_tercile | -0.06 [-0.193, 0.095] | -0.967 | 6915.7 | 0.058 [-0.091, 0.186] | 20163 | 597 |
| price_high_tercile | 0.212 [0.129, 0.405] | -0.933 | 985.7 | -0.197 [-0.399, -0.119] | 27279 | 654 |
| generic_below_median_price | -0.066 [-0.168, 0.026] | -0.999 | 9506.6 | 0.066 [-0.026, 0.168] | 28573 | 714 |
| generic_at_or_above_median_price | 0.182 [0.079, 0.285] | -0.975 | 1888.8 | -0.177 [-0.289, -0.078] | 28843 | 738 |
| no_exact_substitute | 0.218 [-0.161, 0.433] | -0.856 | 95.2 | -0.187 [-0.392, 0.113] | 9339 | 308 |
| one_two_exact_substitutes | 0.142 [0.041, 0.389] | -0.924 | 580.7 | -0.131 [-0.384, -0.04] | 11992 | 349 |
| three_plus_exact_substitutes | -0.016 [-0.117, 0.076] | -0.983 | 4988.2 | 0.016 [-0.074, 0.115] | 52384 | 1212 |
| generic_N | 0.042 [-0.034, 0.123] | -0.989 | 6946.8 | -0.042 [-0.121, 0.034] | 57416 | 1452 |
| brand_S_or_I | 0.167 [0.026, 0.426] | -0.917 | 1193.3 | -0.153 [-0.411, -0.025] | 15826 | 450 |

share_no_exact_substitute: {"all": 0.143, "events_with_strength": 1935}

## predict
```
{
 "trend only (LR)": {
  "AUC": 0.636,
  "AUC_ci": [
   0.61,
   0.66
  ],
  "AP": 0.054,
  "AP_ci": [
   0.043,
   0.066
  ],
  "prec_top1": 0.059,
  "prec_top5": 0.073,
  "AUC_by_year": [
   0.65,
   0.634,
   0.668,
   0.67,
   0.648,
   0.637,
   0.694
  ]
 },
 "product (LR)": {
  "AUC": 0.651,
  "AUC_ci": [
   0.618,
   0.678
  ],
  "AP": 0.053,
  "AP_ci": [
   0.041,
   0.067
  ],
  "prec_top1": 0.059,
  "prec_top5": 0.071,
  "AUC_by_year": [
   0.635,
   0.636,
   0.65,
   0.678,
   0.67,
   0.65,
   0.688
  ]
 },
 "product+market+labeler (LR)": {
  "AUC": 0.682,
  "AUC_ci": [
   0.651,
   0.708
  ],
  "AP": 0.063,
  "AP_ci": [
   0.046,
   0.077
  ],
  "prec_top1": 0.084,
  "prec_top5": 0.088,
  "AUC_by_year": [
   0.664,
   0.658,
   0.697,
   0.725,
   0.721,
   0.672,
   0.674
  ]
 },
 "product+market+labeler (GB)": {
  "AUC": 0.682,
  "AUC_ci": [
   0.661,
   0.703
  ],
  "AP": 0.063,
  "AP_ci": [
   0.05,
   0.076
  ],
  "prec_top1": 0.099,
  "prec_top5": 0.086,
  "AUC_by_year": [
   0.641,
   0.635,
   0.722,
   0.715,
   0.735,
   0.69,
   0.716
  ]
 },
 "market+labeler only (GB)": {
  "AUC": 0.612,
  "AUC_ci": [
   0.584,
   0.634
  ],
  "AP": 0.046,
  "AP_ci": [
   0.035,
   0.056
  ],
  "prec_top1": 0.061,
  "prec_top5": 0.057,
  "AUC_by_year": [
   0.591,
   0.595,
   0.625,
   0.629,
   0.698,
   0.634,
   0.607
  ]
 },
 "full without price (GB)": {
  "AUC": 0.663,
  "AUC_ci": [
   0.638,
   0.687
  ],
  "AP": 0.058,
  "AP_ci": [
   0.047,
   0.071
  ],
  "prec_top1": 0.087,
  "prec_top5": 0.078,
  "AUC_by_year": [
   0.614,
   0.63,
   0.706,
   0.711,
   0.723,
   0.68,
   0.699
  ]
 },
 "AUC gain full GB minus trend-only": [
  0.045,
  0.023,
  0.071
 ],
 "ECE full GB": 0.0062,
 "lead announced next quarter": 0.721,
 "lead announced 2-4 quarters ahead": 0.667,
 "labeler-grouped CV AUC (GB)": 0.697,
 "collapse label year-ahead AUC (GB)": 0.856,
 "collapse base rate": 0.0658,
 "LR coefficients": {
  "log_price_rx": -0.309,
  "hhi": -0.234,
  "yoy": -0.163,
  "age": -0.162,
  "log_rx": -0.157,
  "cat_N": -0.13,
  "log_lab_rx": -0.093,
  "trend": -0.086,
  "lab_recalls8": -0.074,
  "mol_yoy": -0.059,
  "last_drop": -0.056,
  "log_price_unit": -0.052,
  "log_mol_rx": -0.05,
  "unit_EA": -0.036,
  "mol_entries4": -0.024,
  "unit_ML": -0.02,
  "recalled8": -0.009,
  "own_share": -0.003,
  "mol_exits4": 0.007,
  "log_n_sup": 0.015,
  "unit_GM": 0.027,
  "unit_CAP": 0.029,
  "unit_TAB": 0.036,
  "lab_exits4": 0.058,
  "price_trend": 0.06,
  "rel_price_unit": 0.071,
  "cv": 0.104,
  "cat_I": 0.106,
  "cat_S": 0.156,
  "lab_exits_rate": 0.167,
  "lab_n": 0.268
 }
}
```

## prospective
```
{
 "products_scored": 13102,
 "y_fda": {
  "positives": 85,
  "base": 0.0065,
  "AUC": 0.461,
  "AUC_ci": [
   0.371,
   0.573
  ],
  "AP": 0.0065,
  "prec_top1": 0.008,
  "prec_top5": 0.005
 },
 "y_mdrp": {
  "positives": 246,
  "base": 0.0188,
  "AUC": 0.639,
  "AUC_ci": [
   0.577,
   0.702
  ],
  "AP": 0.054,
  "prec_top1": 0.115,
  "prec_top5": 0.078
 }
}
```

## exit_absorb: event_study
```
{"-4": {"own": {"est": -0.079, "ci": [-0.204, 0.022], "cells": 90933, "events": 2359}, "molecule": {"est": 0.035, "ci": [-0.004, 0.071], "cells": 90886, "events": 2359}}, "-3": {"own": {"est": -0.226, "ci": [-0.359, -0.107], "cells": 90924, "events": 2359}, "molecule": {"est": -0.02, "ci": [-0.061, 0.019], "cells": 90837, "events": 2359}}, "-2": {"own": {"est": -0.355, "ci": [-0.502, -0.233], "cells": 90927, "events": 2359}, "molecule": {"est": 0.003, "ci": [-0.051, 0.045], "cells": 90823, "events": 2359}}, "-1": {"own": {"est": -0.457, "ci": [-0.643, -0.298], "cells": 90926, "events": 2359}, "molecule": {"est": -0.014, "ci": [-0.079, 0.045], "cells": 90785, "events": 2358}}, "0": {"own": {"est": -0.579, "ci": [-0.791, -0.391], "cells": 90938, "events": 2359}, "molecule": {"est": -0.035, "ci": [-0.118, 0.029], "cells": 90783, "events": 2358}}, "1": {"own": {"est": -0.893, "ci": [-0.948, -0.85], "cells": 90942, "events": 2359}, "molecule": {"est": -0.093, "ci": [-0.16, -0.016], "cells": 90751, "events": 2357}}, "2": {"own": {"est": -1.017, "ci": [-1.03, -1.003], "cells": 90944, "events": 2359}, "molecule": {"est": -0.091, "ci": [-0.175, -0.026], "cells": 90689, "events": 2357}}, "3": {"own": {"est": -1.037, "ci": [-1.052, -1.025], "cells": 90945, "events": 2359}, "molecule": {"est": -0.035, "ci": [-0.12, 0.033], "cells": 90646, "events": 2356}}, "4": {"own": {"est": -1.049, "ci": [-1.064, -1.035], "cells": 90945, "events": 2359}, "molecule": {"est": -0.064, "ci": [-0.131, 0.01], "cells": 90595, "events": 2357}}}
```

## recall_absorb: event_study_vs_full_baseline
```
{"-2": {"own": {"est": 0.049, "ci": [-0.003, 0.098], "cells": 50140, "events": 1064}, "molecule": {"est": -0.013, "ci": [-0.085, 0.079], "cells": 50140, "events": 1064}}, "-1": {"own": {"est": 0.044, "ci": [-0.039, 0.124], "cells": 50140, "events": 1064}, "molecule": {"est": 0.006, "ci": [-0.067, 0.079], "cells": 50140, "events": 1064}}, "0": {"own": {"est": -0.337, "ci": [-0.406, -0.267], "cells": 50138, "events": 1064}, "molecule": {"est": 0.035, "ci": [-0.049, 0.118], "cells": 50100, "events": 1064}}, "1": {"own": {"est": -0.771, "ci": [-0.842, -0.682], "cells": 50132, "events": 1064}, "molecule": {"est": -0.029, "ci": [-0.129, 0.095], "cells": 50101, "events": 1064}}, "2": {"own": {"est": -0.869, "ci": [-0.99, -0.721], "cells": 50124, "events": 1064}, "molecule": {"est": -0.027, "ci": [-0.116, 0.102], "cells": 50078, "events": 1064}}, "3": {"own": {"est": -0.89, "ci": [-1.031, -0.682], "cells": 48916, "events": 1039}, "molecule": {"est": 0.086, "ci": [-0.05, 0.247], "cells": 48852, "events": 1039}}, "4": {"own": {"est": -0.974, "ci": [-1.08, -0.858], "cells": 47251, "events": 1017}, "molecule": {"est": 0.01, "ci": [-0.104, 0.13], "cells": 47135, "events": 1017}}}
```

## recall_absorb: pretrend_late_vs_early_baseline
```
{"own": {"est": -0.047, "ci": [-0.164, 0.057], "cells": 50086, "events": 1064}, "molecule": {"est": 0.014, "ci": [-0.1, 0.145], "cells": 50031, "events": 1064}}
```