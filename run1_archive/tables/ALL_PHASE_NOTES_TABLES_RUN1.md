# All Run 1 Result Tables (Extracted from `877651b` Phase Notes & `6df0bca` Standby Analysis)

> **Provenance:** Extracted read-only from Git commits `877651b` (Phase 1–7 completion notes) and `6df0bca` (`STANDBY_ACCURACY_ANALYSIS.md`).
> Run 2 files in `outputs/` on local disk were NOT modified.

## Source: `PHASE1_NOTES.md` (2 tables)

### Table 1 — ## Files produced

| File | Contents | Goes into |
|---|---|---|
| `references.bib` | 51 BibTeX entries, grouped by theme A–E | bibliography |
| `related_work.tex` | Section 2: four-theme review, comparison table, gap statement | Section 2 |
| `novelty_and_contributions.tex` | reframed abstract, positioning statement, contribution list, organisation paragraph | Abstract + end of Section 1 |
| `PHASE1_NOTES.md` | this file | not published |

### Table 2 — ## Citation verification — required before submission

| Key | Field(s) to confirm |
|---|---|
| `campello2015hdbscan` | volume, article number |
| `bonfigli2018denoising` | volume, pages |
| `holmegaard2016industrial` | DOI, pages |
| `martins2018imdeld` | full author list, DOI |
| `schirmer2023nilmreview` | volume, pages, DOI |
| `gutowski2006electrical` | pages |
| `dahmus2004environmental` | pages, DOI |
| `devoldere2007improvement` | it is a book chapter — check series/publisher |
| `mouzon2008framework` | volume, pages |
| `chen2013schedule` | DOI |
| `sun2013opportunity` | DOI |
| `frigerio2015energy` | DOI |
| `he2015energy` | volume, pages |
| `li2016energy` | volume, pages, DOI — note the key says 2016 but the year field is 2013; reconcile |

## Source: `PHASE2_NOTES.md` (5 tables)

### Table 1 — ## Files produced

| File | Role |
|---|---|
| `src/features.py` | Task 3 feature engineering — 24 features in 4 groups |
| `experiments/common.py` | shared loading, block sampling, ground-truth-free metrics |
| `experiments/task3_feature_importance.py` | Task 3 |
| `experiments/task4_state_detection.py` | Task 4 main comparison |
| `experiments/task4_sticky_prior_sweep.py` | Task 4b — prior-strength diagnostic |
| `experiments/task4_flicker_diagnosis.py` | Task 4c — why the prior can't work |
| `experiments/baseline_models.py` | Task 5 model zoo (5 neural architectures) |
| `experiments/task5_forecasting_baselines.py` | Task 5 |
| `experiments/make_figures.py` | result figures |
| `outputs/phase2/**` | all tables, JSON, labels, figures, logs |

### Table 2 — ## Task 3 — feature engineering and importance

| group | mutual info | XGBoost gain | SHAP |
|---|---|---|---|
| raw electrical | 0.350 | 0.560 | 0.537 |
| derived electrical | 0.250 | 0.438 | 0.310 |
| rolling statistics | 0.388 | 0.001 | 0.116 |
| temporal | 0.012 | 0.002 | 0.036 |

### Table 3 — ## Task 4 — state detection comparison

| method | flicker % | flicker STANDBY-binary % | median dwell s | physics | schedule % | STANDBY h |
|---|---|---|---|---|---|---|
| K-Means | 78.23 | 49.09 | 2 | 1.00 | 84.4 | 4.38 |
| DBSCAN (28 clusters) | 62.54 | 50.30 | 4 | 1.00 | 84.4 | 4.34 |
| Spectral | 98.18 | 98.82 | 2 | 0.80 | 89.0 | 15.01 |
| GMM (i.i.d.) | 66.94 | 53.55 | 3 | 1.00 | 84.5 | 4.17 |
| GMM-HMM | 44.47 | 44.70 | 13 | 1.00 | 84.5 | 4.16 |
| **GMM-HMM + min-dwell** | **0.00** | **0.00** | **92.5** | **1.00** | **84.5** | **4.20** |
| *reference export* | *44.56* | *45.33* | *12* | *1.00* | *84.5* | *4.18* |

### Table 4 — ## Task 4b/4c — the flicker result, and why it is not what the plan assumed

| min dwell | flicker % | median dwell s | physics | STANDBY h |
|---|---|---|---|---|
| 0 s | 64.09 | 4 | 0.80 | 5.34 |
| 10 s | 0.00 | 153 | 0.80 | 5.34 |
| 30 s | 0.00 | 327 | 0.80 | 5.37 |
| 60 s | 0.00 | 436 | 0.80 | 5.40 |

### Table 5 — ## Task 5 — forecasting baselines

| model | accuracy | macro F1 | **F1 (STANDBY)** | STANDBY MAE (s) | RMSE (s) | params | train (s) |
|---|---|---|---|---|---|---|---|
| XGBoost (sliding window) | 0.933 | 0.753 | **0.685** | **11.63** | 42.99 | 236 trees | 250 |
| **Persistence (no training)** | 0.921 | 0.734 | **0.682** | **12.95** | 49.42 | **0** | **0** |
| GRU encoder-decoder | 0.910 | 0.731 | 0.661 | 13.70 | 49.96 | 121,604 | 502 |
| Seq2Seq LSTM (proposed) | 0.894 | 0.719 | 0.660 | 13.76 | 48.82 | 161,028 | 774 |
| Temporal CNN (TCN) | 0.905 | 0.720 | 0.644 | 15.03 | 54.46 | 131,332 | 524 |
| Transformer (PatchTST) | 0.901 | 0.721 | 0.630 | 14.76 | 49.10 | 310,488 | 324 |
| Vanilla LSTM | 0.895 | 0.714 | 0.621 | 15.60 | 50.34 | 93,816 | 385 |

## Source: `PHASE3_NOTES.md` (9 tables)

### Table 1 — ## Files produced

| File | Role |
|---|---|
| `src/decision.py` | cost model, episode extraction, restart measurement, policies, exact offline optimum |
| `experiments/task6_optimization.py` | Task 6, plus `prepare()` shared with Task 7 |
| `experiments/task7_sensitivity.py` | Task 7 |
| `experiments/make_figures_phase3.py` | five result figures |
| `run_phase3.py` | master runner |
| `outputs/phase3/**` | tables, JSON, traces, figures |

### Table 2 — ### Idle-episode structure

| quantity | value |
|---|---|
| idle episodes | 3,275 (662.7 h) |
| excluded as truncated by an acquisition gap | 51 (187.9 h) |
| usable | 3,224 (474.9 h) |
| — of which the plant left energised (STANDBY) | 86.8 h |
| — of which the plant de-energised (OFF) | 388.1 h |
| median episode | 12 s |
| longest usable episode | 52.2 h |

### Table 3 — ### Q1 — the restart coefficients are measurable, and one of them is not what the plan assumed

| coefficient | estimate | 95% CI | n |
|---|---|---|---|
| restart **delay** | **266 s** | [140, 351] | 126 cold / 682 warm |
| restart **energy**, common 1800 s window | **−6.21 kWh** | [−7.99, −4.64] | 109 cold / 2,526 warm |
| restart energy, milestone-based (descriptive only) | −1.78 kWh | — | 126 / 682 |

### Table 4 — ### Q2 — scenarios are indexed by break-even, not by an invented price

| scenario | break-even | implied delay valuation | restart cost | episodes above | idle h above |
|---|---|---|---|---|---|
| S1_low | 10 min | 1.01 USD/h | 0.075 USD | 228 | 429.4 |
| S2_moderate (headline) | 60 min | 6.09 USD/h | 0.450 USD | 53 | 375.1 |
| S3_high | 240 min | 24.34 USD/h | 1.799 USD | 43 | 359.4 |

### Table 5 — ### The forecaster, and a methodological result worth a paragraph

| model | epoch MAE | Spearman | mean predicted / mean actual |
|---|---|---|---|
| mean-targeting (used) | 7,658 s | 0.672 | 0.40 |
| log-scale + smearing (ablation) | 8,562 s | 0.374 | 0.32 |

### Table 6 — ### Q3/Q4 — policy comparison on 968 held-out episodes (78.3 days)

| policy | S1 (10 min) | S2 (60 min) | S3 (240 min) |
|---|---|---|---|
| never_shutdown | −215 / −530% | −133 / −190% | +163 / 65% |
| observed (status quo) | 0 / 0% | 0 / 0% | 0 / 0% |
| immediate | −237 / −584% | −316 / −451% | −599 / −241% |
| static break-even (the replaced heuristic) | −98 / −242% | −46 / −65% | +175 / 70% |
| ski-rental (no forecast) | −23 / −56% | +24 / 34% | +106 / 43% |
| forecast opt., median estimand | −23 / −56% | −14 / −20% | +180 / 72% |
| forecast opt., no chance constraint | −73 / −180% | +6 / 8% | +173 / 69% |
| **forecast optimisation (proposed)** | **−3 / −8%** | **+39 / 55%** | **+190 / 76%** |
| oracle (offline optimum) | +41 / 100% | +70 / 100% | +249 / 100% |

### Table 7 — ### Regime crossovers (the discussion-section numbers)

| threshold | break-even |
|---|---|
| forecast optimisation overtakes ski-rental | from 0.02 h (everywhere in the sweep) |
| forecast optimisation overtakes the status quo | from **0.27 h** |
| "never shut down" becomes optimal | from **27.5 h** (longest test episode: 24.1 h) |

### Table 8 — ### Sensitivity to the three stated constants

| knob | value | annual saving (USD/yr) | min-off violations |
|---|---|---|---|
| chance confidence | 0 / 0.5 / 0.7 / **0.9** / 0.95 / 0.99 | 6 / 30 / 31 / **39** / 34 / 20 | 19 / 7 / 6 / **2** / 1 / 1 |
| restarts per day | 1 / 2 / **4** / 8 / 100 | **89** / 36 / 39 / 33 / 39 | 1 / 2 / 2 / 2 / 2 |
| minimum off time | 0 / 300 / **600** / 1200 / 1800 s | 6 / 37 / **39** / 37 / 33 | 0 / 3 / 2 / 2 / 2 |

### Table 9 — ### Payback — the honest answer

| case | annual saving per machine |
|---|---|
| central (measured coefficients, break-even 1 h) | **38.6 USD/yr** (unconstrained labels, single seed) |
| central (min-dwell labels, **10-seed mean ± sd**) | **2.92 ± 0.59 USD/yr** (Phase V Task 12C) |
| best cell anywhere on the plane | 6,760 USD/yr |

## Source: `PHASE4_NOTES.md` (8 tables)

### Table 1 — ## Files produced

| File | Role |
|---|---|
| `src/labelling.py` | the uniform labelling procedure applied to every record |
| `tests/test_labelling.py` | equivalence tests against `validate_gmm.py` and Phase II |
| `experiments/task8_multi_machine.py` | Task 8 |
| `experiments/task9_cross_machine.py` | Task 9, parts A and B |
| `experiments/task10_cross_dataset.py` | Task 10 |
| `experiments/make_figures_phase4.py` | six result figures |
| `run_phase4.py` | master runner |
| `outputs/phase4/labelled/*.parquet` | the ten labelled records (680 MB) |
| `outputs/phase4/task8/**` | per-machine characterisation, BIC scans, decision runs, three tables |
| `outputs/phase4/task9/part_a/**` | decision-forecaster transfer matrix |
| `outputs/phase4/task9/part_b/**` | eight trained models, cached test windows, transfer matrix |
| `outputs/phase4/task10/**` | cross-dataset characterisation and transfer |
| `outputs/phase4/figures/**`, `logs/**` | figures and run logs |

### Table 2 — ### The state model holds on the four driven machines and fails on the four auxiliaries

| machine | covered d | STANDBY h | h/covered day | P_standby | physics | PF sep. | I ratio | flicker | Otsu PF | M1 agree |
|---|---|---|---|---|---|---|---|---|---|---|
| pelletizer-I | 63.4 | 88.8 | 1.40 | 4 208 W | **5/5** | 0.722 | 0.359 | 0.00% | 0.474 | 99.4% |
| pelletizer-II | 62.4 | 115.6 | 1.85 | 4 539 W | **5/5** | 0.714 | 0.363 | 0.00% | 0.462 | 99.7% |
| milling-I | 12.2 | 67.1 | 5.52 | 4 553 W | **5/5** | 0.609 | 0.426 | 0.17% | 0.477 | 98.1% |
| milling-II | 12.2 | 64.0 | 5.27 | 5 447 W | **5/5** | 0.523 | 0.326 | 0.00% | 0.583 | 97.7% |
| exhaust-fan-I | 63.7 | 555.6 | 8.73 | 0.3 W | 4/5 | 0.912 | **0.008** | 0.00% | 0.705 | 96.6% |
| exhaust-fan-II | 62.3 | 90.7 | 1.45 | 0.2 W | 3/5 | 0.624 | **0.002** | 0.00% | 0.632 | **55.1%** |
| dpc-I | 63.7 | 57.2 | 0.90 | 0.3 W | 3/5 | 0.307 | **0.009** | 0.00% | 0.236 | 90.3% |
| dpc-II | 62.5 | 72.2 | 1.16 | 9.3 W | 3/5 | **−0.052** | **0.007** | 0.00% | 0.232 | 85.4% |

### Table 3 — ### The decision layer exists on three of eight machines

| machine | idle h | of which energised | P_standby | restart delay | n_cold | decision problem |
|---|---|---|---|---|---|---|
| pelletizer-I | 474.1 | 87.8 (18.5%) | 4 208 W | 270 s | 116 | **well posed** |
| pelletizer-II | 459.7 | 111.1 (24.2%) | 4 539 W | — | **0** | degenerate |
| milling-I | 136.6 | 66.7 (48.8%) | 4 553 W | 8 s | **3** | well posed, unidentified |
| milling-II | 134.0 | 63.8 (47.6%) | 5 447 W | 11.5 s | **18** | well posed, unidentified |
| exhaust-fan-I | 382.6 | 370.7 (96.9%) | 0.3 W | −838 s | 118 | degenerate |
| exhaust-fan-II | 363.8 | 65.7 (18.1%) | 0.2 W | — | 259 | degenerate |
| dpc-I | 465.5 | 54.9 (11.8%) | 0.3 W | 165 s | 89 | degenerate |
| dpc-II | 480.1 | 66.3 (13.8%) | 9.3 W | −166 s | 95 | degenerate |

### Table 4 — ### The min-dwell constraint moves the decision layer, not just the labels

| quantity | Phase I–III export | Phase IV labelling |
|---|---|---|
| idle hours | 474.9 | 474.1 |
| energised idle (STANDBY) h | 86.8 | 87.8 |
| standby power | 3 747 W | 4 208 W |
| restart delay | 266 s | 270 s |
| **usable idle episodes** | **3 224** | **1 312** |
| **median episode** | **12 s** | **90 s** |
| forecast MAE | 7 922 s | 8 098 s |
| head-room (S2) | 71.4 USD/yr | **42.9 USD/yr** |
| proposed policy (S2) | +40.9 USD/yr (**57.3%** of oracle) | +7.2 USD/yr (**16.8%**) |
| ski-rental (S2) | +28.7 USD/yr | −0.3 USD/yr |

### Table 5 — ### Part A: the decision forecaster

| source | annual saving | % of oracle | beats ski-rental |
|---|---|---|---|
| pelletizer-II (same type) | **+8.15** | **21.7%** | yes |
| pelletizer-I (itself) | +2.86 | 7.6% | yes |
| exhaust-fan-I | −1.38 | −3.7% | no |
| dpc-II | −2.51 | −6.7% | no |
| dpc-I | −3.34 | −8.9% | no |
| exhaust-fan-II | −20.4 | −54% | no |
| milling-II | −38.1 | −101% | no |
| milling-I | −45.6 | −121% | no |

### Table 6 — ### Part B: the sequence forecaster

| | macro F1 | F1 (STANDBY) | STANDBY-seconds MAE |
|---|---|---|---|
| trained on the target machine | **0.695** | **0.539** | **16.4 s** |
| same-type transfer (source scaler) | 0.511 | 0.479 | 36.7 s |
| cross-type transfer (source scaler) | 0.286 | 0.076 | 70.8 s |
| cross-type transfer (target scaler) | 0.374 | 0.149 | 44.2 s |
| persistence (no training) | 0.629 | 0.463 | 28.8 s |

### Table 7 — ### Part B: the sequence forecaster

| target | own model | persistence | transferred (median) |
|---|---|---|---|
| pelletizer-I | 0.660 | 0.650 | 0.20 |
| pelletizer-II | 0.607 | 0.432 | 0.43 |
| milling-I | 0.515 | 0.504 | 0.20 |
| milling-II | 0.489 | **0.493** | 0.25 |
| exhaust-fan-I | **0.982** | 0.288 | 0.11 |
| exhaust-fan-II | 0.477 | 0.211 | 0.01 |
| dpc-I | 0.402 | 0.012 | 0.08 |
| dpc-II | 0.563 | 0.552 | 0.12 |

### Table 8 — ## Task 10 — cross-dataset validation

| | CNC (machine) | PV inverter (control) |
|---|---|---|
| channels | 1 | 1 |
| physics checks evaluable | 3/5 | 3/5 |
| checks passed | **3/3** | **2/3** (C5 fails) |
| flicker | 0.00% | 0.00% |
| median dwell | 120 s | 30 s |
| STANDBY | 185.6 h @ 179 W | 41.6 h @ 444 W |
| productive at night (00–05) | 7.9% | **0.0%** |
| productive at midday (10–15) | 34.2% | 54.1% |

## Source: `PHASE5_NOTES.md` (12 tables)

### Table 1 — ## Files produced

| File | Role |
|---|---|
| `src/stats.py` | bootstrap, paired tests, corrections, effect sizes, power |
| `experiments/task12_multiple_runs.py` | Task 12 — repeated runs (forecasting, labelling, decision) |
| `experiments/task11_significance.py` | Task 11 — all significance testing |
| `experiments/make_figures_phase5.py` | five result figures |
| `run_phase5.py` | master runner |
| `outputs/phase5/**` | per-run metrics, predictions, test tables, figures, logs |

### Table 2 — ## Method: four decisions that determine every interval below

| quantity | unit | why |
|---|---|---|
| state-time totals | one-week moving blocks | the duty cycle closes over a week (shift pattern + weekend) |
| decision-layer savings | factory days | the restart cap is per calendar day; episodes within a day share a shift and a production plan |
| forecast errors | test windows, **paired** | the same window attempted by two models is one problem solved twice |

### Table 3 — ## Task 11D — cross-machine tests, and the power that is not there

| comparison | n | mean difference (F1) | p | p-value floor | power at the observed effect |
|---|---|---|---|---|---|
| own model vs persistence, all machines | 8 | **+0.194** | **0.0156** | 0.0078 | 0.41 |
| own model vs persistence, motor machines only | 4 | +0.048 | 0.2500 | **0.1250** | **0.00** |
| local vs transferred sequence model | 8 | **+0.384** | **0.0078** | 0.0078 | — (d = +1.75) |

### Table 4 — ## Task 11C — intervals on the state-time totals

| machine | STANDBY h/covered day | 95% CI | one-week blocks |
|---|---|---|---|
| pelletizer-I | 1.40 | [1.15, 1.63] | 10 |
| pelletizer-II | 1.85 | [1.47, 2.28] | 9 |
| milling-I | 5.52 | [4.58, 6.23] | **2** |
| milling-II | 5.27 | [4.44, 5.89] | **2** |
| exhaust-fan-I | 8.73 | [7.31, 10.03] | 10 |
| exhaust-fan-II | 1.45 | [1.09, 2.07] | 9 |
| dpc-I | 0.90 | [0.71, 1.12] | 10 |
| dpc-II | 1.16 | [0.85, 1.42] | 9 |

### Table 5 — ## Task 11A — forecasting models

| model | seeds | STANDBY F1 (mean ± sd) | min–max | per-window MAE |
|---|---|---|---|---|
| XGBoost | 15 | **0.6893 ± 0.0025** | 0.6847–0.6937 | **11.50 s** |
| Persistence (untrained) | 1 | 0.6815 (deterministic) | — | 12.95 s |
| Transformer | 5 | 0.5945 ± 0.0319 | 0.5422–0.6296 | 17.46 s |
| GRU | 5 | 0.5991 ± 0.0733 | 0.5148–0.6811 | 17.68 s |
| TCN | 5 | 0.5881 ± 0.0496 | 0.5321–0.6438 | 18.67 s |
| Vanilla LSTM | 5 | 0.5784 ± 0.0362 | 0.5403–0.6212 | 19.12 s |
| **Seq2Seq LSTM (proposed)** | 5 | **0.5614 ± 0.0638** | 0.4858–0.6597 | **20.90 s** |

### Table 6 — ### The pre-registered headline test

| quantity | Seq2Seq | persistence | difference | p |
|---|---|---|---|---|
| per-window MAE | 20.90 s | 12.95 s | **+7.95 s (worse)** | 5.7 × 10⁻⁴⁴ |
| horizon-step accuracy | — | — | −0.0574 (worse) | 1.5 × 10⁻¹¹³ |
| STANDBY F1, seed mean | 0.5614 | 0.6815 | **−0.1200** | — |
| STANDBY F1, seed 0 only | 0.6597 | 0.6815 | −0.0218, CI [−0.0418, −0.0026] | excludes zero |

### Table 7 — ## Task 11B — the decision layer

| policy | S1 (10 min) | S2 (60 min) | S3 (240 min) |
|---|---|---|---|
| never_shutdown | −219.8 [−334.4, −131.8] | −157.1 [−275.9, −65.3] | +68.6 [−83.9, +213.3] |
| immediate | −219.7 [−338.4, −126.0] | −307.5 [−429.9, −211.9] | −623.4 [−774.2, −478.4] |
| static_break_even | −166.7 [−290.1, −71.0] | −66.0 [−195.7, +24.2] | +6.3 [−170.3, +168.2] |
| ski_rental | −46.7 [−93.0, −6.8] | +0.0 [−25.0, +28.8] | +30.4 [−78.6, +154.5] |
| **forecast_opt (proposed)** | **−28.5 [−78.7, +0.8]** | **+2.9 [−55.9, +46.2]** | **+94.5 [−58.0, +237.1]** |
| oracle | +25.5 [+14.6, +38.2] | +37.6 [+17.3, +61.2] | +160.8 [+64.7, +266.2] |

### Table 8 — ## Task 11B — the decision layer

| contrast | S1 | S2 | S3 |
|---|---|---|---|
| proposed − status quo | −28.5, p=0.072 | +2.9, p=0.828 | +94.5, p=0.196 |
| proposed − ski-rental | +18.2, p=0.553 | +2.8, p=0.729 | +64.1, p=0.212 |
| proposed − static heuristic | **+138.2, p<0.001** | **+68.9, p=0.001** | **+88.3, p<0.001** |
| proposed − oracle | **−54.0, p<0.001** | **−34.8, p<0.001** | **−66.3, p<0.001** |

### Table 9 — ### 12A — forecasting, 41 runs over 7 models

| | XGBoost | the five neural models |
|---|---|---|
| F1 sd over seeds | 0.0025 | 0.032 – 0.073 |
| worst-to-best swing | 0.009 F1 | 0.081 – 0.166 F1 |

### Table 10 — ### 12B — labelling, 10 seeds, and the finding that matters most

| | over all 10 seeds | over the 7 that pass the physics battery |
|---|---|---|
| STANDBY hours (whole record) | 84.6 ± 28.5 h | **92.4 ± 2.8 h** |
| coefficient of variation | **33.7%** | **3.0%** |
| range | 13.8 – 121.6 h | 87.3 – 94.2 h |
| STANDBY power | 4 570 ± 3 543 W | 4 676 ± 343 W |

### Table 11 — ### 12B — labelling, 10 seeds, and the finding that matters most

| seed | physics | STANDBY | mean power | current ratio | what it actually found |
|---|---|---|---|---|---|
| 6 | 0.80 | 121.6 h | 12 961 W | 0.404 | absorbed a loaded running state |
| 8 | 0.60 | 63.2 h | 0.8 W | 0.0006 | the OFF state |
| 9 | 0.60 | 13.8 h | 1.1 W | 0.0006 | the OFF state |

### Table 12 — ### 12C — decision layer, 10 seeds

| quantity | mean ± sd | range |
|---|---|---|
| proposed policy | **+2.92 ± 0.59 USD/yr** | +2.56 – +4.57 |
| % of oracle | 7.8 ± 1.6% | 6.8 – 12.1 |
| attainable head-room | 37.63 ± 0.00 USD/yr | — |
| forecaster MAE | 8 954 ± 156 s | — |
| shutdowns / min-off violations | 15 / 2 (no seed variance) | — |

## Source: `PHASE6_NOTES.md` (12 tables)

### Table 1 — ## Files produced

| File | Role |
|---|---|
| `experiments/task13a_forecaster_shap.py` | Task 13A — decision forecaster, chance-constraint classifier, window forecaster |
| `experiments/task13b_state_shap.py` | Task 13B — state surrogate, two targets, compared against Phase II's ranking |
| `experiments/task13c_transitions.py` | Task 13C — learned / realised / post-dwell transition matrices, eight machines |
| `experiments/task13e_ablation.py` | Task 13E — the ablation table, CSV and LaTeX |
| `experiments/make_figures_phase6.py` | twelve figures (seven new, five Phase V re-renders) |
| `run_phase6.py` | master runner |
| `paper/explainability.tex` | §7 draft |
| `paper/ablation.tex` | §8 draft |
| `outputs/phase6/**` | attribution tables, raw Shapley arrays, matrices, ablation, figures, logs |

### Table 2 — ### The decision forecaster: the 94.5% figure does not survive, the conclusion does

| feature group | SHAP / gain, Phase I–III labels | SHAP / gain, minimum-dwell labels |
|---|---|---|
| factory calendar (7 features) | **78.0%** / 96.2% | **82.4%** / 96.7% |
| machine history (2) | 18.8% / 2.7% | 13.3% / 2.3% |
| elapsed idle time (1) | 3.2% / 1.2% | 4.3% / 1.0% |

### Table 3 — ### The decision forecaster: the 94.5% figure does not survive, the conclusion does

| feature | gain | SHAP | rank by gain | rank by SHAP |
|---|---|---|---|---|
| `cur_is_weekend` | **63.2%** | **5.1%** | 1 | 5 |
| `onset_hour` | 17.5% | **43.1%** | 2 | 1 |
| `prev_productive_log` | 2.2% | 11.3% | 4 | 3 |

### Table 4 — ### The chance-constraint classifier keys on something else, which is why it is a separate model

| | duration regressor | feasibility classifier |
|---|---|---|
| elapsed idle time | 4.3% (rank 6) | **33.1% (rank 1)** |
| factory calendar | 82.4% | 54.5% |
| machine history | 13.3% | 12.3% |

### Table 5 — ### The window forecaster: an electrical model, and largely a persistence one

| feature group | SHAP share | gain share |
|---|---|---|
| raw electrical | **40.8%** | 24.2% |
| rolling statistics | 23.9% | 20.9% |
| derived electrical | 20.1% | 36.7% |
| temporal / calendar | **11.6%** | 18.1% |
| horizon step index | 3.7% | 0.1% |

### Table 6 — ### The window forecaster: an electrical model, and largely a persistence one

| summary | SHAP share |
|---|---|
| final observed value of the lookback | **43.5%** |
| block means (4 sub-blocks × 24 channels) | 26.4% |
| block standard deviations | 26.3% |
| horizon step index | 3.7% |

### Table 7 — ## Task 13B — the state layer

| channel | SHAP share | gain share | MI rank |
|---|---|---|---|
| `current` | **17.8%** | 28.9% | 4 |
| `power_factor` | **16.9%** | 5.1% | 2 |
| `active_power` | 12.3% | **60.3%** | 1 |
| `apparent_power` | 9.5% | 0.8% | 6 |
| `q_p_ratio` | 7.9% | 2.9% | 3 |

### Table 8 — ## Task 13C — transition structure

| | learned | realised | after min-dwell |
|---|---|---|---|
| OFF → PEAK_LOAD | **0** | **0 events** | **0 events** |
| OFF → WORKING | 1.1e-4 | 129 events | 126 events |
| WORKING → OFF | 9.2e-4 | 124 events | **25 events** |
| PEAK_LOAD → OFF | 0 | 0 events | **3 events** |
| expected dwell, STANDBY | 82 s | 96 s | **246 s** |
| expected dwell, WORKING | 24 s | 25 s | 62 s |

### Table 9 — ## Task 13C — transition structure

| machine | min self-transition (realised) | STANDBY dwell | largest forbidden transition |
|---|---|---|---|
| pelletizer-I | 0.984 | 246 s | 1.9e-4 |
| pelletizer-II | 0.995 | 297 s | 2e-6 |
| milling-I | 0.964 | 111 s | 5e-6 |
| milling-II | 0.935 | 106 s | 3.9e-5 |
| exhaust-fan-I | 0.996 | 6116 s | **3.4e-3** |
| exhaust-fan-II | 0.957 | 23 s | 4.8e-4 |
| dpc-I | 0.993 | 147 s | 3.6e-4 |
| dpc-II | 0.992 | 122 s | 1.6e-4 |

### Table 10 — ## Task 13E — the ablation

| stage | configuration | metric | value |
|---|---|---|---|
| state | GMM only (i.i.d.) | flicker | 66.9% |
| state | + HMM (Viterbi) | flicker | 44.5% |
| state | + minimum dwell | flicker | **0.0%** |
| forecast | no forecaster (persistence) | F1 / MAE | 0.6815 / 12.95 s |
| forecast | + Seq2Seq LSTM | F1 / MAE | 0.5614 ± 0.0638 / 20.90 s |
| forecast | + boosted tree | F1 / MAE | **0.6893 ± 0.0025 / 11.50 s** |
| decision | static break-even | USD/yr | −66.0 [−195.7, +24.2] |
| decision | ski-rental | USD/yr | +0.0 [−25.0, +28.8] |
| decision | + wrong estimand | USD/yr | −28.6 [−155.2, +49.3] |
| decision | + no chance constraint | USD/yr | −15.0 [−62.6, +25.6] |
| decision | + chance constraint (proposed) | USD/yr | **+2.9 [−55.9, +46.2]** |
| bound | oracle | USD/yr | +37.6 [+17.3, +61.2] |

### Table 11 — ## Task 13E — the ablation

| component | contribution | verdict |
|---|---|---|
| HMM | flicker 66.9% → 44.5%, physics unchanged | contributes, partially — a prior cannot remove flicker |
| minimum dwell | flicker 44.5% → 0.0%, median dwell 13 s → 92.5 s | contributes; it is what removes flicker |
| Seq2Seq LSTM | −0.120 F1, +7.95 s MAE against persistence | **does not contribute** |
| boosted tree | +0.008 F1, −1.45 s MAE, p_holm = 7e-4 | contributes; the only trained forecaster that beats not training |
| mean estimand | +31.5 USD/yr over the log-median variant | **largest single decision-layer effect** |
| chance constraint | +17.8 USD/yr; interval still spans zero | contributes to the point estimate only |
| optimisation vs static rule | +68.9 USD/yr, p = 0.001 | contributes; the one significant decision-layer contrast |

### Table 12 — ## Task 13D — figures

| figure | shows |
|---|---|
| `fig_task13a_decision_shap_{phase4,auto}` | beeswarm + Shapley-against-gain, both labellings |
| `fig_task13a_window_shap` | window model by channel and by window summary |
| `fig_task13b_state_shap_phase4` | STANDBY-vs-productive beeswarm + three importance measures |
| `fig_task13c_transition_matrix` | the three 4×4 matrices, log colour, event counts annotated |
| `fig_task13c_transition_graph` | the same as a state graph with expected dwells |
| `fig_task13e_ablation` | the ablation, three panels for three units |
| `fig_p6_cd_diagram` | Phase V critical-difference diagram |
| `fig_p6_decision_forest` | Phase V decision intervals, three scenarios |
| `fig_p6_power_curve` | Phase V power against n, with the observed d marked |
| `fig_p6_standby_hours` | eight machines, weekly-block intervals |
| `fig_p6_seed_stability` | F1 by seed for all seven forecasters |

## Source: `PHASE7_NOTES.md` (3 tables)

### Table 1 — ## Files produced

| File | Role |
|---|---|
| `paper/abstract.tex` | Task 14E — the abstract |
| `paper/introduction.tex` | Task 14E — §1: context, positioning, contributions, organisation |
| `paper/method.tex` | §3 wrapper: overview, data, the two forecasting problems; `\input`s the labeller |
| `paper/state_layer.tex` | §4: features, state-detection comparison, flicker, ground-truth-free validation |
| `paper/forecasting.tex` | Task 14B — §5 (`sec:forecasting`) |
| `paper/significance.tex` | Task 14B — §7 (`sec:significance`) |
| `paper/multimachine.tex` | Task 14B — §8 (`sec:multimachine`) |
| `paper/crossmachine.tex` | Task 14B — §9 (`sec:crossmachine`) |
| `paper/limitations.tex` | Task 14D — §11 |
| `paper/conclusion.tex` | §12 |
| `paper/main.tex` | Task 14C — **generated**; do not edit by hand |
| `generate_paper_draft.py` | assembly + six static checks |

### Table 2 — ### The five table-only results now have figures

| Figure | Carries | Section |
|---|---|---|
| `fig_p7_state_detection` | flicker vs dwell, decoding path as a trajectory; STANDBY hours exposing spectral | `state_layer.tex` §4.2 |
| `fig_p7_min_dwell` | the sweep: flicker collapses, nothing else moves | `state_layer.tex` §4.3 |
| `fig_p7_economic_plane` | break-even, saving, energy, with the zero contour | `decision_layer.tex` §6.6 |
| `fig_p7_transfer` | both 8×8 matrices on one axis convention | `crossmachine.tex` §9.1–9.2 |
| `fig_p7_cross_dataset` | the physics battery check-by-check, and what it fell back on | `crossmachine.tex` §9.3 |

### Table 3 — ### The bibliography is verified

| Entry | What was wrong |
|---|---|
| `holmegaard2016industrial` | **the DOI resolved to a different paper** (…7501697 is Guo & Singh on IoT service levels; the right one is …7501709) |
| `imdeld2018dataset` | **wrong author list** — named J. G. R. C. Gomes, who authored the *paper* but did not deposit the *dataset*, and omitted three depositors |
| `campello2015hdbscan` | page range (`5:1--5:51` → `1--51` + `articleno`) |
| `karlin1988competitive` | issue (`1` → `1--4`) |
| `albers2003online` | issue (`1--2` → `1`) |

## Source: `STANDBY_ACCURACY_ANALYSIS.md` (15 tables)

### Table 1 — ## 1. First: exactly which number is the 74–75%

| Candidate | Value | What it is |
|---|---|---|
| **STANDBY precision (XGBoost, 15 seeds)** | **0.7377 ± 0.0042** | Of the steps the model *calls* STANDBY, 73.8% really are |
| **Macro F1 (XGBoost)** | **0.7530** | Unweighted mean F1 across all four states |

### Table 2 — ### The full per-class picture (this is the table that should be in the paper, and currently is not)

| State | Mean power | Support (steps) | Class share | Precision | Recall | **F1** | Persistence F1 |
|---|---|---|---|---|---|---|---|
| OFF | 0.4 W | 49,120 | 30.0% | 0.988 | 0.993 | **0.990** | 0.990 |
| PEAK_LOAD | 83,097 W | 97,012 | 59.3% | 0.948 | 0.975 | **0.961** | 0.952 |
| **STANDBY** | **4,209 W** | **10,965** | **6.7%** | **0.738** | **0.647** | **0.689** | 0.681 |
| WORKING (ramp band) | 38,400 W | 6,373 | 3.9% | 0.445 | 0.329 | **0.378** | 0.314 |

### Table 3 — ### 2a. The states are not equally frequent

| Class | Share of horizon steps |
|---|---|
| PEAK_LOAD | 59.3% |
| OFF | 30.0% |
| STANDBY | 6.7% |
| WORKING | 3.9% |

### Table 4 — ### 2b. STANDBY *detection* is at 93%. The 69% is a **five-minute-ahead forecast**, not a detection score

| Lead time | XGBoost STANDBY F1 | Persistence STANDBY F1 |
|---|---|---|
| **+10 s (nowcast)** | **0.934** | 0.945 |
| +50 s | 0.836 | 0.836 |
| +60 s | 0.809 | 0.811 |
| +100 s | 0.758 | 0.758 |
| +150 s | 0.676 | 0.667 |
| +200 s | 0.603 | 0.612 |
| +250 s | 0.557 | 0.557 |
| **+300 s** | **0.477** | 0.489 |
| **Pooled (reported)** | **0.678** | 0.682 |

### Table 5 — ### 3a. Misses (3,933 steps missed out of 10,965 true STANDBY)

| Called instead | Share of misses |
|---|---|
| PEAK_LOAD | 65.5% |
| WORKING | 22.0% |
| OFF | 12.4% |

### Table 6 — ### 3b. False alarms (2,528 steps wrongly called STANDBY)

| Actually was | Share of false alarms |
|---|---|
| **WORKING (ramp band)** | **63.3%** |
| PEAK_LOAD | 26.0% |
| OFF | 10.7% |

### Table 7 — ### 3c. Confirming that: 60.6% of STANDBY errors are timing, not classification

| Error location | Share of STANDBY-involved errors (XGBoost) |
|---|---|
| Within 20 s of a real transition | **39.4%** |
| 30–50 s from a real transition | **21.2%** |
| More than 50 s from any transition (genuine bulk error) | 39.4% |

### Table 8 — ### 3c. Confirming that: 60.6% of STANDBY errors are timing, not classification

| Timing tolerance allowed | STANDBY F1 | Precision | Recall |
|---|---|---|---|
| 0 s (as currently reported) | 0.685 | 0.736 | 0.641 |
| ±10 s | 0.703 | 0.763 | 0.652 |
| ±30 s | 0.727 | 0.799 | 0.666 |
| ±50 s | 0.745 | 0.826 | 0.679 |
| ±100 s | 0.779 | 0.878 | 0.700 |

### Table 9 — ### 4a. The model is at 99.3% of the perfect-current-state ceiling

| Predictor | STANDBY F1 |
|---|---|
| **Oracle: perfect current state, held for 300 s** | **0.6945** (P 0.701 / R 0.688) |
| XGBoost (actual) | **0.6893** |
| Persistence (last *observed* state, held) | 0.6815 |

### Table 10 — ### 4b. The horizon is mostly unpredictable by construction

| Property of the test set | Value |
|---|---|
| Windows where the true state never changes across 300 s | **85.6%** |
| Mean true state changes per 300 s window | **0.414** |
| Windows containing any STANDBY at all | 13.5% |
| Windows that are entirely STANDBY | 2.9% |

### Table 11 — ### 5a. The F1 → dollars transfer function is nearly flat

| Change | STANDBY F1 delta | Annual saving delta |
|---|---|---|
| Persistence → XGBoost (best available forecaster) | +0.008 | +1.45 s MAE, p_Holm = 7×10⁻⁴ |
| Adding the chance constraint | — | **+17.8 USD/yr** |
| Targeting the conditional mean instead of median | — | **+31.5 USD/yr** |
| Adaptive optimisation instead of the static break-even rule | — | **+68.9 USD/yr** |

### Table 12 — ### 5a. The F1 → dollars transfer function is nearly flat

| Policy | Saving | 95% CI |
|---|---|---|
| `forecast_opt` (proposed) | +2.86 USD/yr | **[−55.9, +46.2]** |
| `ski_rental` (no forecast at all) | +0.02 USD/yr | [−25.0, +28.8] |

### Table 13 — ### 5b. The window-level error the decision layer actually consumes

| Metric | XGBoost | Persistence |
|---|---|---|
| STANDBY-seconds MAE, all windows | 11.63 s | 12.95 s |
| …on the 13.5% of windows containing STANDBY | 79.65 s | 88.38 s |
| …on the 86.5% with no STANDBY (false-alarm cost) | **1.04 s** | 1.21 s |

### Table 14 — ## 6. Can it be improved anyway? — ranked options

| # | Lever | Expected STANDBY gain | Cost | Assessment |
|---|---|---|---|---|
| **1** | **Report per-horizon, not pooled** | 0.69 → **0.93** at the operationally relevant lead time | Zero — reporting change only | **Do this.** It is not an improvement, it is a correction to a misleading aggregate. |
| **2** | **Add elapsed-dwell as a feature** | est. +0.02 to +0.05 | One retrain | **Genuine gap — see below.** |
| **3** | **Move the decision threshold** | P 0.738 / R 0.647 → balanced ≈ 0.70 F1 | Trivial | Small but free; the model is currently under-calling STANDBY. |
| **4** | **Replace per-step classification with a duration/hazard model** | est. +0.05 to +0.10 | Substantial rework | Best *technical* option; see below. |
| **5** | Report with a stated timing tolerance | 0.685 → 0.745 at ±50 s | Zero | Legitimate if pre-registered and justified by the 600 s min-off constraint. Looks like metric-shopping if added after the fact. |
| **6** | Merge STANDBY + WORKING into one "energised non-productive" class | 0.689 → **0.733** | Zero | **Do not.** It destroys the physics semantics the whole framework rests on. Listed for completeness. |
| **7** | Bigger / different neural architecture | **Negative** | High | Already tested. All five neural models lose to persistence; Seq2Seq LSTM is worst of seven. |
| **8** | More training data from other machines | **Negative** | High | Already tested in Phase IV. Cross-type transfer loses 86% of STANDBY F1; cross-dataset Spearman is −0.245. |

### Table 15 — ## Appendix — sources

| Claim | File |
|---|---|
| Per-class metrics, confusions, horizon decomposition, tolerance curves, oracle ceiling | recomputed from `outputs/phase5/task12/pelletizer-I/forecasting/preds_*.npz` |
| Headline model comparison | `outputs/phase2/task5/pelletizer-I/comparison_table.csv` |
| Seed spreads, significance | `outputs/phase5/task11/pelletizer-I/forecasting_tests.json` |
| Component value in USD/yr | `outputs/phase6/task13e/pelletizer-I/task13e_results.json` |
| Decision-layer bootstrap CIs | `outputs/phase5/task11/pelletizer-I/decision_bootstrap_S2_moderate.json` |
| State powers, shares, physics score, M1 agreement | `outputs/phase4/task8/pelletizer-I/characterisation.json`, `outputs/phase4/task8/table_state_identification.csv` |
| Feature lists (dwell-feature gap) | `outputs/phase5/.../forecasting_seeds.json` vs `outputs/models/pelletizer-I/training_config.json` |
