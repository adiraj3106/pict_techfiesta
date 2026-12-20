# FT-04 AML Tester — Next Steps Roadmap (0.484 F1 → ~0.70+ F1)

Current verified benchmark on synthetic IBM AML HI-Small (Sep 3–10, 2022, chronological 60/20/20 split):
- **CatBoost M1 (raw cats + sqrt wt, 3-seed avg):** PR-AUC `0.3926` `[0.3611, 0.4285]` | F1 `0.4222` | Recall@1% `65.80%`
- **3-Way Logit Blend (XGB + Cat + Temp-GNN, 3-seed avg):** PR-AUC **`0.4283`** `[0.3967, 0.4624]` | F1 **`0.4844`** | ROC-AUC **`0.9730`**

---

## Phase 1 — Quick Wins (CPU-friendly, target: ~0.52–0.56 F1)
1. **USD Currency Normalization & Pair Velocity (`src/derived_features.py`)**
   - Convert `amount_paid` / `amount_received` into a single base currency (USD) using fixed FX lookup rates inferred from same-timestamp cross-currency transactions in the **train split only**.
   - Add exact `(from_account, to_account)` repeat-pair recency, burstiness, and 24h pass-through share.
2. **GFP-Style Subgraph Motif Features** (arXiv:2402.08593)
   - Add rolling counts for **scatter-gather**, **gather-scatter**, **bipartite**, and **2–6 hop directed cycles** across multiple time windows.
   - Feed directly into **CatBoost M1** (`train_catboost_cached.py`).
3. **Re-benchmark LightGBM**
   - Avoid extreme `scale_pos_weight=825` (which stalled at `best_iteration=1`). Test `sqrt` weighting + higher `min_child_samples` / `learning_rate` tuning.

## Phase 2 — The Big Leap (GPU: RTX 4050 6 GB or cloud GPU, target: ~0.64–0.68 F1)
4. **Full 5.08M-tx HI-Small Dataset**
   - Train/evaluate on the full `HI-Small_Trans.csv` instead of the Sep 3–10 slice so multi-day laundering rings aren't truncated at the window boundary.
5. **Run IBM Multi-GNN (`Multi-PNA + EU` / `GATv2 + EU`)**
   - Repository already cloned at `../ibm_multi_gnn`.
   - Uses **reverse message passing**, **port numbering**, **ego IDs**, and **edge updates** on directed multigraphs.
   - With 6 GB VRAM (RTX 4050), use neighbor sampling / smaller batch size (e.g., `batch_size=4096` or `8192`) or run on a 16+ GB cloud GPU for full-graph speed.
   - Export aligned val/test edge probabilities and embeddings keyed by `tx_id`.

## Phase 3 — Beat SOTA & Productize (target: ~0.70–0.72+ F1)
6. **Multi-GNN → CatBoost Level-2 Stacker**
   - Feed `Multi-GNN logits/embeddings + GFP motifs + USD-normalized features + raw categoricals` into **CatBoost** with strict validation-only weight/threshold locking.
   - Evaluate with `scripts/fast_bootstrap_ci.py` (stratified paired bootstrap `B=1000`).
7. **Dashboard & Repo Refresh**
   - Run `export_demo_data.py` after updating it to include finalized CatBoost M1 and 3-way logit blend metrics.
   - Keep the synthetic-data disclaimer (`HI-Small` is agent-based synthetic data) visible in all reports and slides.

## Useful Commands
```powershell
# Run tests
.\work\gnn_trials\.venv-gpu\Scripts\python.exe -m pytest -v

# Re-run finalized 3-seed CatBoost, XGBoost, blend comparison
.\work\gnn_trials\.venv-gpu\Scripts\python.exe scripts\finalize_research_eval.py

# Re-run fast paired bootstrap 95% CIs
.\work\gnn_trials\.venv-gpu\Scripts\python.exe scripts\fast_bootstrap_ci.py

# Regenerate visual summary infographic
.\work\gnn_trials\.venv-gpu\Scripts\python.exe scripts\generate_summary_infographic.py
```
