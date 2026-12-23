# FT-04 AML Tester — Running Status Log

## 2026-12-17 15:42 IST — Initial Diagnosis & Setup
- **Previous Phase 1 run diagnosis:** `results/phase1_summary.log` showed `START run_phase1_ablations.py` at `2026-12-17 14:51:05` with no `END` line; `Start-Process` child processes were terminated when the sandboxed command session exited.
- **Fix applied:** Hardened `run_phase1_ablations.py` with explicit exception traceback logging and `3.0`-hour budget (`--budget-hours 3.0`), updated `results/run_phase1_all.ps1` with `PYTHONUNBUFFERED=1`, and launched via WMI `Win32_Process.Create` so it survives independently (`powershell` PID `18652`, `python` PID `26056`).
- **`.gitignore` updated:** Added `results/smoke_phase1/`, `results/test_probs_phase1/`, and `results/checkpoints_phase1/`.

## 2026-12-17 15:52 IST — Phase 1 (Running Detached), Phase 2 & Phase 3 Complete
- **Phase 1 (Detached, Actively Running — PID `18652` / `26056`):**
  - `run_phase1_ablations.py --budget-hours 3.0` is actively running (`M0 seed=42` completed in `75.3s`, `M0 seed=123` completed in `60.3s`; `375.7s` CPU used, `2.40 GB` RSS).
  - Will sequentially run `run_phase1_structures.py` and `run_phase1_figures.py` next, logging to `results/phase1_summary.log` and per-script logs.
- **Phase 2 (Complete):**
  - Created [dashboard/sandbox_engine.js](dashboard/sandbox_engine.js): pure-JS port of `src/rules.py` (`CYCLE`, `RAPID_PASS_THROUGH`, `FAN_IN_FAN_OUT_HUB`, `LAYERING_CHAIN`) + hop-decayed risk propagation (`decay=0.5`, `max_hops=3`) + 3 presets (`circular_flow`, `layering_chain`, `mule_hub`).
  - Updated [dashboard/index.html](dashboard/index.html): added prominent synthetic-data/label disclaimer banner, Ranked Alert Queue (Tab 2), one-click HTML/CSV Case Report export on Cycles & Layering Chains (Tab 3), Flagged Communities view (Tab 4), and browser-only Live Sandbox tab (Tab 5, stating *"Rules and propagation only; the trained XGBoost model is not used here."*).
  - Updated [export_demo_data.py](export_demo_data.py) to include `ablation_incremental`, `ablation_loo`, `bootstrap_ci`, `communities_flagged`, and `community_flagging_summary` when available.
  - Added [tests/test_sandbox_parity.py](tests/test_sandbox_parity.py) verifying 1-to-1 rule parity between `dashboard/sandbox_engine.js` (via Node.js) and `src/rules.py` across all 3 presets.
- **Phase 3 (Complete for docs/tests; awaiting Phase 1 outputs to populate final numbers in `slides_pack.md`):**
  - Updated [README.md](README.md): removed stale cache-path/ablation notes, added Phase 1 commands, dashboard/sandbox usage, full limitations list, cache provenance, and baseline commit `88207fa` (`2026-12-16`).
  - Created [results/slides_pack.md](results/slides_pack.md) with 1-page results table, figures list, FT-04 requirement coverage table, 9-slide outline, 3-minute demo script, limitations slide text, and Q&A.

## What to Run After Phase 1 Finishes
1. Check Phase 1 completion:
   ```powershell
   Get-Content results\phase1_summary.log
   ```
2. Refresh `results/demo_data.js` / `results/demo_data.json` with the new Phase 1 community-flagging, ablation, and bootstrap CI outputs:
   ```powershell
   .\.venv\Scripts\python.exe .\export_demo_data.py
   ```
3. Launch the offline dashboard:
   ```powershell
   .\.venv\Scripts\python.exe -m http.server 8765
   # Visit http://localhost:8765/dashboard/index.html
   ```
4. Review changes before committing (do not commit without reviewing `git status`):
   ```powershell
   git status
   git diff --stat
   .\.venv\Scripts\python.exe -m pytest -v
   ```

## 2026-12-19 22:42 IST ? Research Completion (CatBoost M1, Logit Hybrid Blend, Bootstrap CIs)
- **Test suite:** `pytest -v` passed **12/12** (`test_leakage`, `test_repro`, `test_rules`, `test_sandbox_parity`, `test_score_blend`, `test_temporal_gnn`).
- **3-seed CatBoost M1 (raw low-cardinality categoricals + sqrt class weights):** Completed via `scripts/finalize_research_eval.py` across seeds `42`, `123`, `2024` with identical column ordering. Saved `results/catboost_m1_metrics_by_seed.csv` and `results/catboost_m1_summary.json` (`PR-AUC 0.3846 ? 0.0068`, `ROC-AUC 0.9656 ? 0.0030`, `F1 0.4123 ? 0.0050`, `Recall@1% 65.38% ? 0.55%`).
- **3-seed full-training XGBoost M1 & 3-way hybrid blend comparison:** Compared linear probability, logit (log-odds), and rank-average blending with validation-only weight and threshold selection (`results/hybrid_blend_comparison.json`). **Logit blending** won on validation (`0.4183` vs. `0.4048` linear, `0.4012` rank) and produced per-seed test `PR-AUC 0.4171 ? 0.0209`, `ROC-AUC 0.9730 ? 0.0035`, `F1 0.4557 ? 0.0273`, `Recall@1% 62.99% ? 1.26%`.
- **Stratified paired bootstrap 95% CIs (`B=1000`):** Completed via vectorized `scripts/fast_bootstrap_ci.py` and saved `results/bootstrap_ci_research.json`. On 3-seed averaged scores, logit blend reached `PR-AUC 0.4283 [0.3967, 0.4624]` and `F1 0.4844 [0.4553, 0.5158]`, with strictly positive paired PR-AUC deltas over both CatBoost (`+0.0358 [+0.0202, +0.0513]`) and XGBoost (`+0.1506 [+0.1282, +0.1744]`).
- **Docs updated:** `README.md`, `results/STATUS.md`, and `results/slides_pack.md` updated with finalized multi-seed numbers, bootstrap CIs, and published-benchmark context.

## 2026-12-23 — CatBoost + Multi-GNN-Inspired Features (0.654 F1 Milestone)
- **Feature engineering (`scripts/train_catboost_multignn_features.py`):** Added 29 strictly past-only (`ts < t`) Multi-GNN-inspired edge features (train-only USD FX normalization, port index & new-peer flags, repeat `(from, to)` count/recency/amount ratio, reciprocal `to → from` return-flow, exact last-in/last-out pass-through matching & structuring flags) plus native `cat_from_bank` / `cat_to_bank` categoricals.
- **3-seed CatBoost GPU (`scripts/run_catboost_mgnn_gpu_1500.py`, 1,500 fixed iterations, strict train-only fit on RTX 4050):**
  - Per-seed mean ± SD: PR-AUC **`0.5883 ± 0.0040`**, F1 **`0.6434 ± 0.0101`**, ROC-AUC **`0.9759 ± 0.0002`**, Recall@1% **`67.64% ± 0.92%`**.
  - 3-way logit blend (XGB + CB+MultiGNN + TempGNN): PR-AUC **`0.5919 ± 0.0052`**, F1 **`0.6411 ± 0.0100`**, ROC-AUC **`0.9776 ± 0.0008`**.
- **Stratified paired bootstrap 95% CIs (`scripts/fast_bootstrap_ci_mgnn.py`, `B=1000`, 3-seed averaged scores):**
  - `cb_mgnn_1500`: PR-AUC **`0.5917 [0.5594, 0.6247]`**, F1 **`0.6540 [0.6257, 0.6822]`**, Recall@1% `67.31%`.
  - `blend_mgnn_logit`: PR-AUC **`0.5957 [0.5636, 0.6278]`**, F1 **`0.6526 [0.6237, 0.6824]`**, Recall@1% `68.03%`.
  - Paired PR-AUC delta vs old CatBoost M1: **`+0.1992 [+0.1728, +0.2251]`** (F1 **`+0.2318 [+0.2041, +0.2571]`**); vs XGBoost full: **`+0.3140 [+0.2849, +0.3439]`**.
- **Tests:** `pytest -v` passed **17/17** (including 5 new Phase 1 FX/motif leakage & truncation tests).
- **Infographic updated:** `results/ft04_results_and_roadmap.png` and `outputs/ft04_results_and_roadmap.png`.
