"""Train M0/M1/M2 on cached features with train-only negative downsampling."""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluate import aggregate_seed_metrics, compute_classification_metrics
from src.models import train_and_tune_xgboost


def main():
    cfg=yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8")); out=Path(cfg.get("output_dir","results"))
    cache_path=Path((out/"feature_cache_path.txt").read_text(encoding="utf-8").strip())
    meta=json.loads((out/"feature_cache_metadata.json").read_text(encoding="utf-8"))
    print(f"Loading external feature cache: {cache_path}",flush=True)
    data=pd.read_parquet(cache_path)
    groups=meta["feature_groups"]
    train_mask=data.split.to_numpy()=="train"; val_mask=data.split.to_numpy()=="val"; test_mask=data.split.to_numpy()=="test"
    y_all=data.label.to_numpy(dtype=np.int8); y_train_full=y_all[train_mask]; y_val=y_all[val_mask]; y_test=y_all[test_mask]
    npos=int(y_train_full.sum()); nneg=int(len(y_train_full)-npos); neg_keep=min(nneg,20*npos)
    print(f"Train: {len(y_train_full):,} rows ({npos:,} positives, {nneg:,} negatives); cap={neg_keep:,} negatives (20:1); val/test={int(val_mask.sum()):,}/{int(test_mask.sum()):,}",flush=True)
    m1_groups=["G1","G2","G3","G4"]+( ["G5"] if groups.get("G5") else [])
    model_groups={"M0":["G1"],"M1":m1_groups,"M2":m1_groups+["G6"]}
    seeds=[int(x) for x in cfg.get("seeds",[42,123,2024])]
    xcfg=cfg.get("models",{}).get("xgboost",{})
    topk=[.001,.01]
    records=[]; train_log=[]; m1_val_by_seed={};
    val_full_m1=None

    for model_name, grp_names in model_groups.items():
        cols=[c for g in grp_names for c in groups[g]]
        X_train_all=data.loc[train_mask,cols].astype(np.float32,copy=False)
        X_val=data.loc[val_mask,cols].astype(np.float32,copy=False)
        X_test=data.loc[test_mask,cols].astype(np.float32,copy=False)
        print(f"\n{model_name}: {len(cols)} features",flush=True)
        for seed in seeds:
            rng=np.random.default_rng(seed)
            pos_idx=np.flatnonzero(y_train_full==1); neg_idx=np.flatnonzero(y_train_full==0)
            if neg_keep < len(neg_idx):
                sampled_neg=np.sort(rng.choice(neg_idx,size=neg_keep,replace=False))
            else:
                sampled_neg=neg_idx
            selected=np.sort(np.concatenate([pos_idx,sampled_neg]))
            y_sample=y_train_full[selected]
            # Inverse retention weights restore the original training negative mass;
            # scale_pos_weight then matches the full-split class ratio.
            weight=np.ones(len(selected),dtype=np.float32)
            neg_selected=(y_sample==0)
            weight[neg_selected]=nneg/max(1,len(sampled_neg))
            X_sample=X_train_all.iloc[selected]
            t0=time.perf_counter()
            model,params,threshold=train_and_tune_xgboost(
                X_sample,y_sample,X_val,y_val,cfg_xgb=xcfg,seed=seed,
                sample_weight=weight,full_train_class_counts=(npos,nneg))
            fit_sec=time.perf_counter()-t0
            val_prob=model.predict_proba(X_val)[:,1]
            test_prob=model.predict_proba(X_test)[:,1]
            val_ap=float(params["val_pr_auc"])
            test_metrics=compute_classification_metrics(y_test,test_prob,threshold,top_k_fractions=topk)
            records.append({"model":model_name,"seed":seed,"train_rows":len(selected),
                            "train_positives":npos,"train_negatives_sampled":len(sampled_neg),
                            "val_pr_auc":val_ap,"threshold":threshold,**test_metrics})
            train_log.append({"model":model_name,"seed":seed,"fit_and_tune_seconds":fit_sec,
                              "best_params":json.dumps(params)})
            if model_name=="M1": m1_val_by_seed[seed]=val_ap
            print(f"{model_name} seed={seed}: val PR-AUC={val_ap:.6f}; test PR-AUC={test_metrics['pr_auc']:.6f}; fit+tune={fit_sec:.1f}s",flush=True)
            del model,params,val_prob,test_prob,X_sample,weight
            gc.collect()

        # One full-training M1 reference at seed 42, scored on validation only.
        if model_name=="M1":
            t0=time.perf_counter()
            full_model,full_params,_=train_and_tune_xgboost(
                X_train_all,y_train_full,X_val,y_val,cfg_xgb=xcfg,seed=seeds[0],
                full_train_class_counts=(npos,nneg))
            full_seconds=time.perf_counter()-t0
            full_val_prob=full_model.predict_proba(X_val)[:,1]
            full_test_prob=full_model.predict_proba(X_test)[:,1]
            pred_dir=Path("work/model_predictions"); pred_dir.mkdir(parents=True,exist_ok=True)
            full_predictions=pd.concat([
                pd.DataFrame({"tx_id":data.loc[val_mask,"tx_id"].to_numpy(),"split":"val","score":full_val_prob}),
                pd.DataFrame({"tx_id":data.loc[test_mask,"tx_id"].to_numpy(),"split":"test","score":full_test_prob}),
            ],ignore_index=True)
            full_predictions.to_csv(pred_dir/f"xgboost_m1_full_seed_{seeds[0]}.csv",index=False)
            val_full_m1={"model":"M1_full_training","seed":seeds[0],
                         "val_pr_auc":float(full_params["val_pr_auc"]),
                         "train_rows":len(y_train_full),"seconds":full_seconds,
                         "best_params":full_params,
                         "prediction_file":str(pred_dir/f"xgboost_m1_full_seed_{seeds[0]}.csv")}
            del full_model,full_params,full_val_prob,full_test_prob,full_predictions; gc.collect()
        del X_train_all,X_val,X_test; gc.collect()

    # Weekday remains a separate M1 sensitivity run; it uses validation only and does not enter metrics.csv.
    sens_col=meta["sensitivity_column"]
    sens_cols=[c for g in m1_groups for c in groups[g]]+[sens_col]
    Xtr=data.loc[train_mask,sens_cols].astype(np.float32,copy=False)
    Xva=data.loc[val_mask,sens_cols].astype(np.float32,copy=False)
    sens_rows=[]
    pos_idx=np.flatnonzero(y_train_full==1); neg_idx=np.flatnonzero(y_train_full==0)
    for seed in seeds:
        rng=np.random.default_rng(seed); sampled_neg=np.sort(rng.choice(neg_idx,size=neg_keep,replace=False))
        selected=np.sort(np.concatenate([pos_idx,sampled_neg])); ys=y_train_full[selected]
        sw=np.ones(len(selected),dtype=np.float32); sw[ys==0]=nneg/max(1,len(sampled_neg))
        t0=time.perf_counter()
        _,params,_=train_and_tune_xgboost(Xtr.iloc[selected],ys,Xva,y_val,cfg_xgb=xcfg,seed=seed,
                                         sample_weight=sw,full_train_class_counts=(npos,nneg))
        sens_rows.append({"seed":seed,"features":len(sens_cols),"val_pr_auc":float(params["val_pr_auc"]),
                          "fit_and_tune_seconds":time.perf_counter()-t0})
        print(f"M1 weekday sensitivity seed={seed}: val PR-AUC={params['val_pr_auc']:.6f}",flush=True)
        gc.collect()
    pd.DataFrame(sens_rows).to_csv(out/"weekday_sensitivity_validation.csv",index=False)

    raw=pd.DataFrame(records)
    agg=aggregate_seed_metrics(raw.to_dict(orient="records"))
    agg=agg.rename(columns={"pr_auc_mean":"pr_auc_mean","roc_auc_mean":"roc_auc_mean",
                            "f1_mean":"minority_f1_mean","f1_std":"minority_f1_std",
                            "precision_mean":"precision_mean","precision_std":"precision_std",
                            "recall_mean":"recall_mean","recall_std":"recall_std",
                            "recall_at_0_1pct_mean":"recall_at_0_1pct_mean",
                            "recall_at_1_0pct_mean":"recall_at_1_0pct_mean"})
    metrics_cols=["model","n_seeds","pr_auc_mean","pr_auc_std","roc_auc_mean","roc_auc_std",
                  "minority_f1_mean","minority_f1_std","precision_mean","precision_std",
                  "recall_mean","recall_std","recall_at_0_1pct_mean","recall_at_0_1pct_std",
                  "recall_at_1_0pct_mean","recall_at_1_0pct_std"]
    metrics=agg[[c for c in metrics_cols if c in agg.columns]].copy()
    metrics.to_csv(out/"metrics.csv",index=False)
    raw.to_csv(out/"metrics_by_seed.csv",index=False)
    pd.DataFrame(train_log).to_csv(out/"model_fit_log.csv",index=False)
    m1_ds=m1_val_by_seed[seeds[0]]
    cmp=pd.DataFrame([{"training":"downsampled_20_to_1_seed42","val_pr_auc":m1_ds},
                      {"training":"full_training_seed42","val_pr_auc":val_full_m1["val_pr_auc"]}])
    cmp["full_minus_downsampled"]=[np.nan,val_full_m1["val_pr_auc"]-m1_ds]
    cmp.to_csv(out/"m1_downsampling_validation_comparison.csv",index=False)
    delta=float(metrics.loc[metrics.model=="M2","pr_auc_mean"].iloc[0]-metrics.loc[metrics.model=="M1","pr_auc_mean"].iloc[0])
    spread=float(max(metrics.loc[metrics.model.isin(["M1","M2"]),"pr_auc_std"]))
    sentence=(f"M2 beat M1 by {delta:.6f} PR-AUC, exceeding the larger seed standard deviation ({spread:.6f})."
              if delta>spread else f"M2 did not beat M1 by more than the seed spread: ΔPR-AUC={delta:.6f}; larger M1/M2 seed SD={spread:.6f}.")
    with (out/"report.md").open("a",encoding="utf-8") as f:
        f.write("\n\n## M0/M1/M2 results (3 seeds; train negatives sampled only)\n\n")
        f.write(f"- Kept all {npos:,} training positives; sampled {neg_keep:,} negatives per seed (up to 20:1) with inverse-retention weights and the original training class ratio. Validation and test rows were not downsampled. Thresholds were selected on validation.\n")
        f.write(f"- M1 validation PR-AUC comparison: seed 42 downsampled `{m1_ds:.6f}`; full training split `{val_full_m1['val_pr_auc']:.6f}`. Full-training reference runtime `{val_full_m1['seconds']:.1f}s`.\n")
        f.write(f"- Weekday sensitivity validation PR-AUC is separate in `weekday_sensitivity_validation.csv`; it is not in the main feature set or `metrics.csv`.\n")
        f.write(f"- **{sentence}**\n\n")
        f.write("```text\n"+metrics.to_string(index=False,float_format=lambda x:f"{x:.6f}")+"\n```\n")
        f.write("\n")
    print("\nmetrics.csv:",flush=True); print(metrics.to_string(index=False,float_format=lambda x:f"{x:.6f}"),flush=True)
    print(f"\nM1 validation PR-AUC: downsampled seed42={m1_ds:.6f}; full train seed42={val_full_m1['val_pr_auc']:.6f}",flush=True)
    print(sentence,flush=True)

if __name__=="__main__": main()
