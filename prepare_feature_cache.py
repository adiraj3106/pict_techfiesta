"""Tune-independent final feature build, one full-window rule pass, and parquet cache."""
from __future__ import annotations

import gc
import json
import threading
import time
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import yaml

from src.data import load_dataset_from_config
from src.features import assemble_feature_groups, build_g1_raw_features, build_g2_account_history_features
from src.graph import compute_rolling_past_communities
from src.propagation import compute_past_only_risk_propagation
from src.rules import run_rule_engine_and_structural_stats
from src.run_pipeline import verify_g5_no_leakage


def stage(name, fn):
    proc = psutil.Process(); rss0 = proc.memory_info().rss; peak = [rss0]; stop = threading.Event()
    def sample():
        while not stop.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss); stop.wait(.02)
    t = threading.Thread(target=sample, daemon=True); t.start(); t0 = time.perf_counter()
    value = fn(); elapsed = time.perf_counter() - t0
    peak[0] = max(peak[0], proc.memory_info().rss); stop.set(); t.join()
    info = {"stage": name, "seconds": elapsed, "rss_before_mb": rss0/2**20,
            "peak_rss_mb": peak[0]/2**20, "rss_increase_mb": max(0, peak[0]-rss0)/2**20}
    print(f"{name}: {elapsed:.2f}s | peak RSS {info['peak_rss_mb']:.0f} MiB (+{info['rss_increase_mb']:.0f} MiB)", flush=True)
    return value, info


def rule_metrics(df, rules_df):
    cols = [("CYCLE", "rule_CYCLE"), ("RAPID_PASS_THROUGH", "rule_RAPID_PASS_THROUGH"),
            ("FAN_IN_FAN_OUT_HUB", "rule_FAN_IN_FAN_OUT_HUB"),
            ("LAYERING_CHAIN", "rule_LAYERING_CHAIN"), ("ANY_RULE", "rule_ANY")]
    rows=[]
    for split in ("train", "val", "test"):
        mask = df.split.to_numpy() == split; y = df.label.to_numpy(dtype=np.int8)[mask]
        base=float(y.mean()) if len(y) else 0
        for rule, col in cols:
            pred=rules_df[col].to_numpy(dtype=bool)[mask]
            tp=int(((y==1)&pred).sum()); fp=int(((y==0)&pred).sum()); fn=int(((y==1)&~pred).sum())
            prec=tp/max(1,tp+fp); rec=tp/max(1,tp+fn)
            rows.append({"split":split,"rule":rule,"rows":int(mask.sum()),"base_rate":base,
                         "alerts":int(pred.sum()),"tp":tp,"fp":fp,"fn":fn,
                         "precision":prec,"recall":rec,"lift":prec/max(base,1e-12)})
    return pd.DataFrame(rows)


def main():
    cfg=yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8")); out=Path(cfg.get("output_dir","results")); out.mkdir(parents=True,exist_ok=True)
    stages=[]; t_all=time.perf_counter()
    (df, split_stats), s=stage("load_filter_split",lambda: load_dataset_from_config(cfg,mode="sample")); stages.append(s)
    n=len(df); print(f"Window rows={n:,}; split rows={split_stats['train']['rows']:,}/{split_stats['val']['rows']:,}/{split_stats['test']['rows']:,}",flush=True)
    ev=cfg.get("evaluation",{}); r_cfg=cfg.get("rules",{})
    (rules,_),s=stage("rules_final_params_full_window",lambda:run_rule_engine_and_structural_stats(
        df,r_cfg,max_exported_cycles=0,max_exported_chains=0,include_reasons=False)); stages.append(s)
    (comm,snapshots),s=stage("rolling_communities_6h",lambda:compute_rolling_past_communities(
        df,float(cfg.get("graph",{}).get("snapshot_interval_hours",6)),
        int(cfg.get("graph",{}).get("min_snapshot_edges",5)),int(cfg.get("seeds",[42])[0]))); stages.append(s)
    g5_ok,s=stage("g5_prefix_leakage_check",lambda:verify_g5_no_leakage(
        df,comm,float(cfg.get("graph",{}).get("snapshot_interval_hours",6)),
        int(cfg.get("graph",{}).get("min_snapshot_edges",5)),int(cfg.get("seeds",[42])[0]))); stages.append(s)
    if not g5_ok: raise RuntimeError("G5 prefix leakage check failed; refusing to cache features")
    def g1g2():
        both=build_g1_raw_features(df,include_day_of_week=True)
        weekday=both.pop("g1_day_of_week").rename("sensitivity_g1_day_of_week")
        history=build_g2_account_history_features(df,windows_hours=cfg.get("features",{}).get("windows_hours",[1,24,168]))
        return both,history,weekday
    (g1,g2,weekday),s=stage("G1_G2_and_weekday_sensitivity",g1g2); stages.append(s)
    pcfg=cfg.get("propagation",{})
    g6,s=stage("G6_propagation",lambda:compute_past_only_risk_propagation(
        df,rules["rule_ANY"].to_numpy(),decay_factor=float(pcfg.get("decay_factor",.5)),
        max_hops=int(pcfg.get("max_hops",3)),window_hours=float(pcfg.get("window_hours",168)),
        seed_weight=float(pcfg.get("seed_weight",1)))); stages.append(s)
    (X,groups),s=stage("assemble_feature_groups",lambda:assemble_feature_groups(
        g1,g2,rules,comm,g6,include_g5=bool(cfg.get("features",{}).get("include_g5_communities",True)))); stages.append(s)
    # Keep weekday solely as a separately labeled sensitivity column, outside G1 and all main models.
    # Preserve low-cardinality raw categories for CatBoost. The XGBoost feature
    # groups keep their deterministic numeric hashes; these extra columns are
    # consumed only by the separate CatBoost challenger.
    categorical_columns = ["cat_payment_format", "cat_payment_currency", "cat_receiving_currency"]
    raw_categories = pd.DataFrame(
        {
            "cat_payment_format": df["payment_format"].astype(str).to_numpy(),
            "cat_payment_currency": df["payment_currency"].astype(str).to_numpy(),
            "cat_receiving_currency": df["receiving_currency"].astype(str).to_numpy(),
        }
    )
    cache=(X.join(weekday.astype(np.int8)).join(raw_categories).join(df[["tx_id","label","split"]].reset_index(drop=True)))
    cache_path=Path('cache') / 'pict_aml_hi_small_sep03_sep10_features.parquet'
    cache_path.parent.mkdir(exist_ok=True)
    _,s=stage("write_parquet_cache",lambda:cache.to_parquet(cache_path,index=False,compression="zstd")); stages.append(s)
    total=time.perf_counter()-t_all
    snap_by_split={}
    for name in ("train","val","test"):
        part=df[df.split==name]; lo=int(part.ts_sec.min()); hi=int(part.ts_sec.max())
        snap_by_split[name]=sum(lo < int(rec["boundary_ts_sec"]) <= hi for rec in snapshots)
    cache_metadata={"cache_path":str(cache_path),"feature_groups":groups,"feature_columns":list(X.columns),
                    "sensitivity_column":"sensitivity_g1_day_of_week",
                    "categorical_columns":categorical_columns,"rows":n,
                    "split_stats":split_stats,"snapshot_count":len(snapshots),
                    "snapshots_by_split":snap_by_split,"g5_prefix_check_passed":g5_ok,
                    "rules":r_cfg,"stage_metrics":stages,"total_seconds":total}
    (out/"feature_cache_metadata.json").write_text(json.dumps(cache_metadata,indent=2,default=str),encoding="utf-8")
    (out/"feature_cache_path.txt").write_text(str(cache_path),encoding="utf-8")
    # Final rule metrics are computed once from this full-window pass; tuning never used test rows.
    rm=rule_metrics(df,rules); rm.to_csv(out/"rules_metrics_by_split.csv",index=False)
    rm[rm.split=="test"].to_csv(out/"rules_metrics_test.csv",index=False)
    with (out/"report.md").open("a",encoding="utf-8") as f:
        f.write("\n\n## Selected-window feature build and rule evaluation\n\n")
        f.write(f"- Window: {cfg['data']['time_window']['start_day']} through {cfg['data']['time_window']['end_day']} inclusive ({n:,} rows).\n")
        f.write(f"- Final 6-hour rolling community snapshots: {len(snapshots)}; per split: `{snap_by_split}`.\n")
        f.write(f"- G5 prefix check passed: `{g5_ok}`. Weekday is cached only as `{cache_metadata['sensitivity_column']}` and excluded from main feature groups.\n")
        f.write(f"- Feature cache: `{cache_path}` (Parquet, Zstandard).\n")
        f.write(f"- Total load, feature build and cache time: {total:.2f}s; peak RSS: {max(x['peak_rss_mb'] for x in stages):.0f} MiB.\n\n")
        f.write("| Stage | Seconds | Peak RSS MiB | Increase MiB |\n|---|---:|---:|---:|\n")
        for x in stages: f.write(f"| {x['stage']} | {x['seconds']:.2f} | {x['peak_rss_mb']:.0f} | {x['rss_increase_mb']:.0f} |\n")
        f.write("\nFinal test-split rule metrics were calculated once after validation-only parameter selection; see `results/rules_metrics_test.csv`.\n")
    print(f"\nFEATURE CACHE={cache_path}\nROWS={n:,}; COLUMNS={cache.shape[1]}; SNAPSHOTS={len(snapshots)} ({snap_by_split}); G5_CHECK={g5_ok}; TOTAL_SECONDS={total:.1f}",flush=True)
    print("\nFINAL RULE METRICS BY SPLIT (test metrics reported once):",flush=True)
    print(rm.to_string(index=False,float_format=lambda x:f"{x:.6f}"),flush=True)

if __name__=="__main__": main()

