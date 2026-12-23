# FT-04 AML Tester — Presentation Draft

This draft reflects the currently checked-in results and the current dashboard behavior. Items listed as pending below should not be presented as completed results.

## Current Results (Synthetic HI-Small Data)

Evaluation window: Sep 3–10, 2022. Chronological 60/20/20 split. Test split: 641,622 transactions, 826 positive labels (0.1287%, random PR-AUC baseline ≈ 0.0013). Metrics below are 3-seed means ± SD (ddof=1 across seeds `42`, `123`, `2024`).

| Model | Feature groups / method | Test PR-AUC | Test ROC-AUC | F1 | Precision | Recall | Recall@1% |
|---|---|---:|---:|---:|---:|---:|---:|
| M0 (downsampled) | G1 (tx-only XGBoost) | 0.0491 ± 0.0049 | 0.9250 ± 0.0017 | 0.1339 | 9.54% | 22.76% | 40.40% |
| M1 (downsampled) | G1–G5 (XGBoost) | 0.2593 ± 0.0177 | 0.9679 ± 0.0031 | 0.2964 | 27.10% | 32.73% | 58.64% |
| M2 (downsampled) | G1–G6 (XGBoost) | 0.2596 ± 0.0195 | 0.9634 ± 0.0077 | 0.2930 | 27.99% | 31.28% | 59.40% |
| XGBoost M1 (full train) | G1–G5, all 1.92M train rows | 0.2626 ± 0.0225 | 0.9587 ± 0.0106 | 0.3052 | 33.41% | 28.61% | 55.37% |
| M3 Temporal GNN (G1 + G2) | Temporal graph + past-only history | 0.1344 ± 0.0294 | 0.9570 ± 0.0043 | — | 23.98% | 17.72% | 40.40% |
| M3 Temporal GNN (G2–G5) | Temporal graph + rules, cycles, communities | 0.2255 ± 0.0441 | 0.9680 ± 0.0050 | 0.2912 | 31.75% | 26.92% | 55.61% |
| **CatBoost M1 (full train)** | G1–G5 + raw cats + sqrt weight | **0.3846 ± 0.0068** | 0.9656 ± 0.0030 | **0.4123** | 42.40% | 40.19% | **65.38%** |
| **3-way Linear Blend** | XGB + Cat + GNN (val-selected) | 0.3975 ± 0.0285 | 0.9715 ± 0.0033 | 0.4412 | **52.91%** | 37.97% | 61.46% |
| **3-way Logit Blend (best)** | XGB + Cat + GNN (log-odds, val-selected) | **0.4171 ± 0.0209** | **0.9730 ± 0.0035** | **0.4557** | 51.25% | **41.28%** | 62.99% |
| **CatBoost + MultiGNN (1500 GPU)** | G1–G5 + D + 29 MultiGNN feats + bank CTR | **0.5883 ± 0.0040** | 0.9759 ± 0.0002 | **0.6434** | **78.55%** | **54.72%** | **67.64%** |
| **New 3-way Logit Blend (best)** | XGB + CB+MultiGNN + GNN (val-selected) | **0.5919 ± 0.0052** | **0.9776 ± 0.0008** | 0.6411 | 77.65% | **54.72%** | **67.64%** |

### Stratified Paired Bootstrap 95% CIs (`B=1000`, 3-seed averaged scores)

| Model / Delta | Test PR-AUC [95% CI] | F1 [95% CI] | Recall@1% |
|---|---|---|---:|
| XGBoost M1 (full train) | 0.2777 `[0.2463, 0.3095]` | 0.3209 `[0.2898, 0.3535]` | 55.75% |
| Temporal GNN (G2–G5) | 0.2510 `[0.2215, 0.2822]` | 0.3190 `[0.2868, 0.3533]` | 56.23% |
| CatBoost M1 (raw cats) | 0.3926 `[0.3611, 0.4285]` | 0.4222 `[0.3941, 0.4524]` | **65.80%** |
| **3-way Logit Blend** | **0.4283 `[0.3967, 0.4624]`** | **0.4844 `[0.4553, 0.5158]`** | 63.04% |
| Δ CatBoost − XGBoost | **+0.1148 `[+0.0937, +0.1379]`** | — | — |
| Δ CatBoost − Temporal GNN | **+0.1415 `[+0.1102, +0.1723]`** | — | — |
| Δ Logit Blend − CatBoost | **+0.0358 `[+0.0202, +0.0513]`** | — | — |
| Δ Logit Blend − XGBoost | **+0.1506 `[+0.1282, +0.1744]`** | — | — |

The M0→M1 comparison shows about a 5.3× PR-AUC increase on this synthetic test split. M2's PR-AUC is effectively unchanged from M1; do not claim a meaningful gain from G6 risk propagation. Native-category CatBoost + sqrt class weights drove the largest single-model jump (`+0.1148` PR-AUC over full-train XGBoost), and **logit (log-odds) blending** properly normalized model probability scales to beat CatBoost alone by `+0.0358` PR-AUC (95% CI strictly positive, ~333× the `0.001287` random baseline).

**Published literature context (for Q&A / next steps):** Graph Feature Preprocessor + boosted trees (arXiv:2402.08593) reports up to +8% minority F1 over GNN baselines via fast subgraph motif counts. Specialized IBM Multi-GNN architectures (Egressy, Altman et al., AAAI) report ~0.64–0.68 minority F1 on the full 5.08M-row HI-Small graph using multigraph port numbering, ego IDs, reverse message passing, and edge updates — a clear future upgrade path beyond our Sep 3–10 prototype.

M3 represents accounts as nodes and transfers as directed time-stamped edges, scores events from prior-hour account memory, and updates memory only after scoring each hour. Adding G3/G4/G5 to its edge inputs raised validation PR-AUC from the G2 baseline's ~0.208 to 0.258 ± 0.035; the selected model's held-out test PR-AUC was 0.2255 ± 0.0360 across three seeds. It improves on the earlier G2-only M3, but remains below M1/M2. These are seed-to-seed standard deviations, not confidence intervals, and the evaluation remains synthetic.

Standalone rules: `ANY_RULE` precision 0.23%, recall 16.83%; `CYCLE` precision 9.09%, recall 5.69%. The test base rate is 0.1287%. These are benchmark results on synthetic labels, not real-world AML performance.

## What Is Ready to Show

- Dashboard benchmark and recorded model metrics.
- Temporal GNN benchmark and interactive top-score graph-context view (seed 42 case scores; multi-seed mean ± SD metrics).
- Ranked alert queue with an investigation workspace: uncalibrated M2 score vs. validation threshold, rule-derived account path, SHAP feature drivers, and browser-session-only demo dispositions.
- Cycle/layering view with a graph, hop-by-hop replay, transaction table, and case-report/CSV export controls. Export files still need a final browser download check before the team relies on them live.
- Browser sandbox with circular-flow, layering-chain, and mule-hub presets, editable transfers, rule alerts, and propagated risk. It runs rules and propagation only; the trained XGBoost model is not run in the sandbox.
- Synthetic-data and offline-evaluation disclaimers are visible in the dashboard.

The Flagged Communities tab now shows 18 flagged community IDs from a 15,616-community past-only export. Aggregate community transaction precision/recall were not included in that export, so do not claim community-level performance from this table.

## Current FT-04 Coverage and Remaining Work

| Brief capability / deliverable | Current state |
|---|---|
| Transaction graph construction | Implemented in pipeline; dashboard case view is available |
| Community detection | Rolling past-only community flags are shown in the dashboard (18 flagged IDs); aggregate transaction precision/recall are not exported |
| Suspicious-account identification | Account-history and model-ranked alert views available; a production investigator workflow is out of scope |
| Circular transaction detection | Rule implemented; cycle view available; standalone `cycles.csv` export pending/unverified |
| Multi-hop transaction analysis | Layering rule and chain view available; standalone `chains.csv` export pending/unverified |
| Risk propagation | Implemented; measured G6 uplift is negligible within seed variation |
| Investigation dashboard | Benchmark, alert, network replay, flagged community examples, and rules-only sandbox views available |
| Ablation analysis and result figures | Pending; do not include ablation or figure claims |
| Bootstrap confidence intervals | Pending; do not report confidence intervals |
| Full-training vs. downsampling comparison | Pending for this presentation status; leave out the comparison |
| GNN | Temporal account-memory model with past-only G2/G3/G4/G5 inputs evaluated across 3 seeds; test PR-AUC 0.2255 ± 0.0360, below M1/M2 |
| Real-data validation | Not done; all reported evaluation data is synthetic |
| Trained-model live detection | Not implemented; interactive sandbox uses rules and propagation only |
| Code review | Pending |

## Suggested Deck (7 Slides)

1. **FT-04 and the detection problem** — explain why suspicious money movement can be a multi-account pattern; introduce the network-level goal.
2. **Data and evaluation setup** — IBM AML HI-Small is synthetic; show the Sep 3–10 window, 3.21M rows, chronological split, and 0.1287% test base rate.
3. **System overview** — four rules, past-only feature groups, M0/M1/M2 XGBoost, and M3 temporal account GNN. Label the sandbox as rules-only.
4. **Model comparison** — show M0→M1 PR-AUC (0.0491→0.2593), G2-only M3 (0.1344 ± 0.0294), and G2+G3/G4/G5 M3 (0.2255 ± 0.0360). Explain that added past-only structural inputs improved M3, but it still did not beat M1/M2. Keep the synthetic-data caveat on the slide.
5. **What propagation added** — M2 PR-AUC 0.2596 vs M1 0.2593; explain that the difference is within seed variation and does not support a meaningful improvement claim.
6. **Dashboard walkthrough** — benchmark → ranked alert explanation → cycle replay → temporal GNN case view → custom sandbox transfer. Use case exports only if the browser download is verified on the demo computer.
7. **Limitations and next steps** — synthetic-only evaluation, GNN underperforms M1/M2, no live XGBoost scoring, community/export/ablation/CI artifacts pending, code review and rehearsal still to do.

## Three-Minute Demo Walkthrough

1. **Benchmark (45 sec):** Show the synthetic-data notice and M0/M1/M2 comparison. Say explicitly that M1 is the meaningful observed jump; G6 did not materially improve PR-AUC.
2. **Alert workspace (45 sec):** Open Alert Triage and inspect the first row. Compare the uncalibrated M2 score with its validation threshold, show its rule-derived account path and SHAP drivers, then mark it “Keep for review.” Say that the positive label is synthetic and the disposition is stored only in this browser session.
3. **Network view (40 sec):** Select the first closed cycle, reset replay, then play the five transfers. Point out the return to the origin and the large amount change between hops 3 and 4. Call this a synthetic test-data pattern, not proof of real laundering.
4. **Temporal GNN view (40 sec):** Select a high-scoring M3 test transfer and inspect the highlighted edge plus previous-account context. State the three-seed test mean (0.2255 ± 0.0360 PR-AUC), say it improves on G2-only M3 but remains below M1/M2, and label the benchmark synthetic.
5. **Sandbox (25 sec):** Load Circular Flow and point out the rule-alert and propagated-risk changes. State that this interaction does not invoke a trained model.

## Limitations to State Clearly

- HI-Small is an agent-based synthetic dataset; performance does not establish performance on real bank data.
- The interactive sandbox runs rules and hop-decayed propagation only. It is not a live trained-model detector.
- M3's G3/G4/G5 extension improved three-seed test PR-AUC over the earlier G2-only model, but remains below M1/M2 and does not justify replacing them.
- G6 did not show a meaningful PR-AUC improvement over M1 in the recorded three-seed evaluation.
- Ablation results, bootstrap confidence intervals, full-training comparison, and result figures are pending/unverified. Cycle and chain example exports exist in the current working tree; confirm browser downloads and source provenance before treating them as verified deliverables.
- The system is a hackathon evaluation prototype, not a production AML decision system.

## Likely Questions

- **Why did you add a GNN?** To test whether temporal account-to-account message passing adds value over hand-built features. Past-only G3/G4/G5 inputs improved the GNN over its G2-only baseline, but it did not beat M1/M2, so it remains an experimental comparator.
- **Why include G6 if it did not improve PR-AUC?** It was evaluated as a candidate feature group. The measured result is weak, so the presentation reports that honestly rather than claiming a lift.
- **How did you reduce leakage risk?** The reported split is chronological and feature construction is designed to use strictly earlier events. State only the leakage checks that have been run and reviewed by the team.
- **Does the demo score new transfers with XGBoost?** No. The interactive sandbox reruns browser-side rules and propagation. The ranked model alerts are precomputed evaluation results.
- **Can this detect real laundering?** That has not been established. The current evaluation uses synthetic data and requires real-data validation before any such claim.
