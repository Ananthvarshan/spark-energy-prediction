# Run 1 Complete Archive (`run1_archive/`)

This folder preserves **all recoverable Run 1 (Aug 2–5, 2026) data, figures, tables, phase notes, and LaTeX paper sources** separately from Run 2 (`outputs/` on local disk).

> **Run 2 untouched:** Nothing inside `outputs/`, `overleaf_upload/`, `final_submission/`, or `paper/` was altered or erased when creating this archive.

## Provenance & Commit History
- **Commit `877651b`** (`2026-08-05 23:20:39 +0530`, `moorthi-personal`): *"Phase 7 completed and paper draft finalized"* — source of `PHASE1_NOTES.md` through `PHASE7_NOTES.md`.
- **Commit `6df0bca`** (`2026-09-09 12:43:41 +0530`, `moorthi-personal`): *"Added threshold test, presentation generator, overleaf packer, and standby analysis docs"* — source of `overleaf_project.zip` (all 55 Run 1 figures, `ablation_table.tex`, and 18 modular `.tex`/`.bib` files) plus `STANDBY_ACCURACY_ANALYSIS.md`, `threshold_accuracy_test.py`, `generate_presentation_doc.py`, and `pack_for_overleaf.py`.
- **Why Run 1 matters:** Run 1 is the complete **$k=4$ (`OFF / STANDBY / WORKING / PEAK_LOAD`)** run across all 8 IMDELD machines, CNC + PV cross-dataset validation, and **all 7 forecasting models** (XGBoost, Persistence, Transformer, GRU, TCN, Vanilla LSTM, Seq2Seq LSTM) evaluated on the same **5,449 held-out windows**.

## Folder Contents
- **`figures/`** — **55 figure files** across Phases 2–7:
  - `figures/phase2/` (5 PNGs: Task 3, Task 4, Task 5)
  - `figures/phase3/` (5 PNGs: Task 6, Task 7)
  - `figures/phase4/` (6 PNGs: Task 8, Task 9 transfer, Task 10 cross-dataset)
  - `figures/phase5/` (5 PNGs: Task 11 CD diagram, forecast pairwise, decision/state CI, power)
  - `figures/phase6/` (24 files: 12 PNGs + 12 PDFs — Task 13a/b/c/e + publication figures)
  - `figures/phase7/` (10 files: 5 PNGs + 5 PDFs — final publication figures)
- **`tables/`** —
  - `ablation_table.tex` (exact generated LaTeX table from `6df0bca:overleaf_project.zip`)
  - `ALL_LATEX_TABLES_RUN1.tex` (all LaTeX `table` environments from `paper_modular/` + `main_10pages.tex`)
  - `ALL_PHASE_NOTES_TABLES_RUN1.md` (66 Markdown tables compiled from `PHASE1–7_NOTES.md` and `STANDBY_ACCURACY_ANALYSIS.md`)
- **`phase_notes/`** — `PHASE1_NOTES.md` through `PHASE7_NOTES.md` from commit `877651b`.
- **`paper_modular/`** — 18 modular `.tex`/`.bib` manuscript files from `6df0bca:overleaf_project.zip`.
- **`paper_10pages/`** — `main_10pages.tex` and `references.bib` (Run 1 10-page paper version).
- **`extracted_figures_from_pdf/`** — `paper_overview.pdf` and the 7 PNGs extracted from it (including `fig_page_7_Im5.png` = Run 1 `fig_standby_hours.png`).
- **`extras_6df0bca/`** — `STANDBY_ACCURACY_ANALYSIS.md`, `threshold_accuracy_test.py`, `generate_presentation_doc.py`, `pack_for_overleaf.py`.

## Complete Figure List (`figures/`)
| Source Path in `6df0bca` | Local Path in `run1_archive/` | Size (B) |
|---|---|---:|
| `outputs/phase2/figures/pelletizer-I/fig_task3_feature_importance.png` | `figures\phase2\pelletizer-I\fig_task3_feature_importance.png` | 196293 |
| `outputs/phase2/figures/pelletizer-I/fig_task3_state_physics.png` | `figures\phase2\pelletizer-I\fig_task3_state_physics.png` | 132629 |
| `outputs/phase2/figures/pelletizer-I/fig_task4_state_detection.png` | `figures\phase2\pelletizer-I\fig_task4_state_detection.png` | 272421 |
| `outputs/phase2/figures/pelletizer-I/fig_task4_transition_matrix.png` | `figures\phase2\pelletizer-I\fig_task4_transition_matrix.png` | 124959 |
| `outputs/phase2/figures/pelletizer-I/fig_task5_forecasting.png` | `figures\phase2\pelletizer-I\fig_task5_forecasting.png` | 190220 |
| `outputs/phase3/figures/pelletizer-I/fig_task6_episodes.png` | `figures\phase3\pelletizer-I\fig_task6_episodes.png` | 308542 |
| `outputs/phase3/figures/pelletizer-I/fig_task6_forecaster.png` | `figures\phase3\pelletizer-I\fig_task6_forecaster.png` | 247278 |
| `outputs/phase3/figures/pelletizer-I/fig_task6_policies.png` | `figures\phase3\pelletizer-I\fig_task6_policies.png` | 353012 |
| `outputs/phase3/figures/pelletizer-I/fig_task7_economic_plane.png` | `figures\phase3\pelletizer-I\fig_task7_economic_plane.png` | 339159 |
| `outputs/phase3/figures/pelletizer-I/fig_task7_sensitivity.png` | `figures\phase3\pelletizer-I\fig_task7_sensitivity.png` | 226881 |
| `outputs/phase4/figures/fig_task10_cross_dataset.png` | `figures\phase4\fig_task10_cross_dataset.png` | 204973 |
| `outputs/phase4/figures/fig_task8_difficulty.png` | `figures\phase4\fig_task8_difficulty.png` | 167638 |
| `outputs/phase4/figures/fig_task8_headroom.png` | `figures\phase4\fig_task8_headroom.png` | 229237 |
| `outputs/phase4/figures/fig_task8_states.png` | `figures\phase4\fig_task8_states.png` | 419683 |
| `outputs/phase4/figures/fig_task9_decision_transfer.png` | `figures\phase4\fig_task9_decision_transfer.png` | 293289 |
| `outputs/phase4/figures/fig_task9_sequence_transfer.png` | `figures\phase4\fig_task9_sequence_transfer.png` | 345774 |
| `outputs/phase5/figures/fig_task11_cd_diagram.png` | `figures\phase5\fig_task11_cd_diagram.png` | 76125 |
| `outputs/phase5/figures/fig_task11_decision_ci.png` | `figures\phase5\fig_task11_decision_ci.png` | 168208 |
| `outputs/phase5/figures/fig_task11_forecast_pairwise.png` | `figures\phase5\fig_task11_forecast_pairwise.png` | 343119 |
| `outputs/phase5/figures/fig_task11_power.png` | `figures\phase5\fig_task11_power.png` | 298661 |
| `outputs/phase5/figures/fig_task11_state_ci.png` | `figures\phase5\fig_task11_state_ci.png` | 203095 |
| `outputs/phase6/figures/fig_p6_cd_diagram.pdf` | `figures\phase6\fig_p6_cd_diagram.pdf` | 13636 |
| `outputs/phase6/figures/fig_p6_cd_diagram.png` | `figures\phase6\fig_p6_cd_diagram.png` | 102231 |
| `outputs/phase6/figures/fig_p6_decision_forest.pdf` | `figures\phase6\fig_p6_decision_forest.pdf` | 25830 |
| `outputs/phase6/figures/fig_p6_decision_forest.png` | `figures\phase6\fig_p6_decision_forest.png` | 232991 |
| `outputs/phase6/figures/fig_p6_power_curve.pdf` | `figures\phase6\fig_p6_power_curve.pdf` | 18906 |
| `outputs/phase6/figures/fig_p6_power_curve.png` | `figures\phase6\fig_p6_power_curve.png` | 211009 |
| `outputs/phase6/figures/fig_p6_seed_stability.pdf` | `figures\phase6\fig_p6_seed_stability.pdf` | 21828 |
| `outputs/phase6/figures/fig_p6_seed_stability.png` | `figures\phase6\fig_p6_seed_stability.png` | 247531 |
| `outputs/phase6/figures/fig_p6_standby_hours.pdf` | `figures\phase6\fig_p6_standby_hours.pdf` | 16297 |
| `outputs/phase6/figures/fig_p6_standby_hours.png` | `figures\phase6\fig_p6_standby_hours.png` | 187627 |
| `outputs/phase6/figures/fig_task13a_decision_shap_auto.pdf` | `figures\phase6\fig_task13a_decision_shap_auto.pdf` | 252423 |
| `outputs/phase6/figures/fig_task13a_decision_shap_auto.png` | `figures\phase6\fig_task13a_decision_shap_auto.png` | 644337 |
| `outputs/phase6/figures/fig_task13a_decision_shap_phase4.pdf` | `figures\phase6\fig_task13a_decision_shap_phase4.pdf` | 242227 |
| `outputs/phase6/figures/fig_task13a_decision_shap_phase4.png` | `figures\phase6\fig_task13a_decision_shap_phase4.png` | 620987 |
| `outputs/phase6/figures/fig_task13a_window_shap.pdf` | `figures\phase6\fig_task13a_window_shap.pdf` | 22010 |
| `outputs/phase6/figures/fig_task13a_window_shap.png` | `figures\phase6\fig_task13a_window_shap.png` | 252989 |
| `outputs/phase6/figures/fig_task13b_state_shap_phase4.pdf` | `figures\phase6\fig_task13b_state_shap_phase4.pdf` | 313784 |
| `outputs/phase6/figures/fig_task13b_state_shap_phase4.png` | `figures\phase6\fig_task13b_state_shap_phase4.png` | 605273 |
| `outputs/phase6/figures/fig_task13c_transition_graph.pdf` | `figures\phase6\fig_task13c_transition_graph.pdf` | 21837 |
| `outputs/phase6/figures/fig_task13c_transition_graph.png` | `figures\phase6\fig_task13c_transition_graph.png` | 225288 |
| `outputs/phase6/figures/fig_task13c_transition_matrix.pdf` | `figures\phase6\fig_task13c_transition_matrix.pdf` | 43342 |
| `outputs/phase6/figures/fig_task13c_transition_matrix.png` | `figures\phase6\fig_task13c_transition_matrix.png` | 251449 |
| `outputs/phase6/figures/fig_task13e_ablation.pdf` | `figures\phase6\fig_task13e_ablation.pdf` | 27074 |
| `outputs/phase6/figures/fig_task13e_ablation.png` | `figures\phase6\fig_task13e_ablation.png` | 305644 |
| `outputs/phase7/figures/fig_p7_cross_dataset.pdf` | `figures\phase7\fig_p7_cross_dataset.pdf` | 25278 |
| `outputs/phase7/figures/fig_p7_cross_dataset.png` | `figures\phase7\fig_p7_cross_dataset.png` | 302724 |
| `outputs/phase7/figures/fig_p7_economic_plane.pdf` | `figures\phase7\fig_p7_economic_plane.pdf` | 53384 |
| `outputs/phase7/figures/fig_p7_economic_plane.png` | `figures\phase7\fig_p7_economic_plane.png` | 190034 |
| `outputs/phase7/figures/fig_p7_min_dwell.pdf` | `figures\phase7\fig_p7_min_dwell.pdf` | 24806 |
| `outputs/phase7/figures/fig_p7_min_dwell.png` | `figures\phase7\fig_p7_min_dwell.png` | 244636 |
| `outputs/phase7/figures/fig_p7_state_detection.pdf` | `figures\phase7\fig_p7_state_detection.pdf` | 29958 |
| `outputs/phase7/figures/fig_p7_state_detection.png` | `figures\phase7\fig_p7_state_detection.png` | 333596 |
| `outputs/phase7/figures/fig_p7_transfer.pdf` | `figures\phase7\fig_p7_transfer.pdf` | 73140 |
| `outputs/phase7/figures/fig_p7_transfer.png` | `figures\phase7\fig_p7_transfer.png` | 471423 |

## What Is NOT Stored Here (and Not Needed for Paper Writing)
- Run 1's raw intermediate `.csv`, `.json`, `.npz`, and `.parquet` arrays in `outputs/` were excluded from Git by `.gitignore` and overwritten on local disk on Aug 6 & Aug 13, 2026 by Run 2.
- Every final metric, table, confidence interval, $p$-value, and high-resolution figure needed for writing and submitting the paper IS preserved in `figures/`, `tables/`, `phase_notes/`, and `paper_modular/` above.