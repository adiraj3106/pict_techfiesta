# Phase 2 Handoff — IBM Multi-GNN on HI-Small (5.08M tx)

**Last updated:** 2026-12-20 10:42 IST
**Hardware verified:** NVIDIA GeForce RTX 4050 Laptop GPU (`6,141 MiB` VRAM), `torch 2.14.1+cu130`, `torch_geometric 2.8.1`, `pyg_lib 0.10.0+pt214cu130`.

---

## 1. What Is Already Set Up & Fixed
Everything in `work/ibm_multi_gnn/` is ready to run on Windows + Python 3.11 + CUDA 13.0:

1. **Formatted full 5.08M-row dataset:**
   - Script: `work/ibm_multi_gnn/format_kaggle_pandas.py` (pandas replacement for `datatable`).
   - Output: `work/ibm_multi_gnn/data/Small_HI/formatted_transactions.csv` (`5,078,345` rows, `515,088` accounts, `5,177` positives).
   - Config: `work/ibm_multi_gnn/data_config.json` points to `work/ibm_multi_gnn/data` and `work/ibm_multi_gnn/checkpoints`.
2. **Vectorized port numbering (`~12s` instead of `~30–45 min`):**
   - `work/ibm_multi_gnn/data_util.py` (`_fast_in_ports`) verified 100% identical to original `ports()` on unique timestamps.
3. **PyG 2.8.1 compatibility:**
   - `work/ibm_multi_gnn/train_util.py`: patched `AddEgoIds.__call__` → `AddEgoIds.forward`.
4. **Installed dependencies in `work/ft04/work/gnn_trials/.venv-gpu`:**
   - `wandb` and `pyg_lib-0.10.0+pt214cu130` installed cleanly.

---

## 2. Live Smoke-Test Finding (RTX 4050 6 GB VRAM)
- **Observed with default `--num_neighs 100 100 --batch_size 4096`:**
  - GPU utilization: `100%`, VRAM: **`5,800 / 6,141 MiB`** (near ceiling).
  - Speed: `~3.5–5.0s / batch` (`794` batches/epoch) → **~50–60 min per epoch**.
- **Recommended fast setting for 6 GB VRAM:**
  - Use `--num_neighs 25 25 --batch_size 2048` (or `30 30`) so subgraphs stay ~2.5–3.5 GB VRAM and epochs run ~5–10× faster.

---

## 3. Exact Commands to Run / Resume

### Fast Multi-GIN run (recommended on RTX 4050 6 GB)
```powershell
cd work\ibm_multi_gnn
..\ft04\work\gnn_trials\.venv-gpu\Scripts\python.exe main.py `
  --data Small_HI --model gin --emlps --reverse_mp --ego --ports `
  --num_neighs 25 25 --batch_size 2048 --n_epochs 30 --testing --save_model --tqdm
```

### Multi-PNA run (after GIN)
```powershell
cd work\ibm_multi_gnn
..\ft04\work\gnn_trials\.venv-gpu\Scripts\python.exe main.py `
  --data Small_HI --model pna --emlps --reverse_mp --ego --ports `
  --num_neighs 25 25 --batch_size 2048 --n_epochs 30 --testing --save_model --tqdm
```

### Log file location
- Training logs: `work/ibm_multi_gnn/logs/logs.log`

---

## 4. Next Step After Training Completes (Phase 3)
1. Run `--inference` to export validation & test edge probabilities keyed by `EdgeID` / `tx_id`.
2. Align with `work/ft04` (note: `ft04` evaluates the Sep 3–10 slice `3,207,867` rows, while `Small_HI` uses all `5,078,345` rows — match on `(Timestamp, from_account, to_account, Amount Paid)` or `EdgeID` for the overlapping Sep 3–10 val/test rows).
3. Feed Multi-GNN scores into CatBoost M1 (`train_catboost_cached.py`) or logit-blend via `scripts/finalize_research_eval.py` + `scripts/fast_bootstrap_ci.py`.
