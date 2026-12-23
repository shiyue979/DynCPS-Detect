#!/usr/bin/env python3
"""Regenerate main-paper Tables II–V as CSV panels from the frozen archive.

Python 3.10+ standard library; outputs long-form numeric CSV panels.
"""
from __future__ import annotations
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev
from audit_splits_and_metrics import ROOT, read_csv, require, single

SITES = {"01": "Basic", "02": "Semiurban", "03": "Rural"}
METHODS = {"GeCo": "GeCo", "GDN": "GDN", "MLP": "MLP", "TabM": "TabM", "A1": "DynCPS-Detect"}
CONDITIONS = ("clean", "loss25", "loss75", "delay05", "jitter")
SEEDS = (11, 23, 37, 53, 71)


def write_rows(path, rows):
    require(bool(rows), f"No rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def total(rows, key):
    return sum(int(float(r[key])) for r in rows)


def mean_float(rows, key):
    return mean(float(r[key]) for r in rows)


def clock_tables():
    a = read_csv("results/clock_replays_by_seed.csv")
    panel_a, panel_b = [], []
    for site, name in SITES.items():
        s = str(int(site))
        x, y, u = [single(a, site=s, arm=k, case="clean") for k in ("C", "P", "OR")]
        p = dict(site=site, grid=name, rural_posthoc=site == "03", attacks=int(x["events"]), reporting_hits=int(y["hits"]),
                 content_hits=int(x["hits"]), union_hits=int(u["hits"]), delta_hits=int(u["hits"])-int(x["hits"]),
                 content_early=int(x["early"]), union_early=int(u["early"]), delta_early=int(u["early"])-int(x["early"]),
                 content_normal_notices=int(x["notices"]), union_normal_notices=int(u["notices"]),
                 normal_seconds=int(u["normal_s"]), union_notices_per_hour=float(u["hour"]),
                 benign_hits=int(u["benign_hits"]), benign_events=int(u["benign_n"]))
        panel_a.append(p)
        for c in ("delay05", "jitter", "loss25", "loss75"):
            cases = [f"{c}_{seed}" for seed in SEEDS] if c.startswith("loss") else [c]
            base = [single(a, site=s, arm="C", case=k) for k in cases]
            union = [single(a, site=s, arm="OR", case=k) for k in cases]
            panel_b.append(dict(site=site, grid=name, rural_posthoc=site=="03", condition=c, replay_count=len(cases),
                                delta_hits=mean(int(u["hits"])-int(v["hits"]) for v,u in zip(base,union)),
                                delta_notices_per_hour=mean(float(u["hour"])-float(v["hour"]) for v,u in zip(base,union))))
    summable = [k for k,v in panel_a[0].items() if isinstance(v,int) and not isinstance(v,bool)]
    t = dict(site="Total", grid="All", rural_posthoc="includes Rural post hoc")
    t.update({k:sum(r[k] for r in panel_a) for k in summable})
    t["union_notices_per_hour"] = t["union_normal_notices"] * 3600 / t["normal_seconds"]
    # Align the total row to the column order used for all grids.
    panel_a.append({k:t[k] for k in panel_a[0]})
    require((t["content_hits"],t["union_hits"],t["content_normal_notices"],t["union_normal_notices"])==(55,70,204,204), "Table II totals changed")
    return panel_a,panel_b


def ranking_values():
    """Equal outer-fold means, then equal delivery-case means; used for Table III and Fig. 4."""
    file_names = {"01":"01_basic","02":"02_semiurban","03":"03_rural"}
    archived = read_csv("results/table_III.csv")
    out = []
    for site,name in SITES.items():
        raw=read_csv(f"results/fold_scores_{file_names[site]}.csv")
        for arm,method in METHODS.items():
            for pressure in CONDITIONS:
                cases=[f"{pressure}_{seed}" for seed in SEEDS] if pressure.startswith("loss") else [pressure]
                by_case=[]
                for case in cases:
                    rows=[single(raw,site=site,case=case,mode="receiver",fold=str(fold),arm=arm) for fold in range(1,7)]
                    by_case.append((mean_float(rows,"operational_auroc"),mean_float(rows,"operational_aupr")))
                auroc,ap=(mean(v[i] for v in by_case) for i in (0,1))
                source=single(archived,site=site,pressure=pressure,mode="receiver",arm=arm)
                require(math.isclose(auroc,float(source["operational_auroc"]),abs_tol=1e-9) and math.isclose(ap,float(source["operational_aupr"]),abs_tol=1e-9), f"Ranking summary mismatch: {site}/{arm}/{pressure}")
                out.append(dict(site=site,grid=name,role="reserved_local_fit" if site=="03" else "development",method=method,condition=pressure,replay_count=len(cases),outer_folds=6,auroc=auroc,ap=ap))
    return out


def table_iii(ranks):
    out=[]
    for site in SITES:
        cell=[r for r in ranks if r["site"]==site and r["condition"]=="clean"]
        external=[r for r in cell if r["method"]!="DynCPS-Detect"]
        for r in cell:
            own=r["method"]=="DynCPS-Detect"
            out.append(dict(r,delta_auroc_vs_best_external=r["auroc"]-max(b["auroc"] for b in external) if own else "",delta_ap_vs_best_external=r["ap"]-max(b["ap"] for b in external) if own else ""))
    return out


def table_iv():
    raw=read_csv("results/sustained_interventions_by_seed.csv")
    a=[]
    for site,name in SITES.items():
        for k,m in (("minusB","Without state"),("minusR","Without relation"),("minusF","Without communication"),("Full","Full model")):
            r=single(raw,site=str(int(site)),case="clean",arm=k)
            auroc=float(r["auc"]);full=float(r["auc_full"])
            a.append(dict(site=site,grid=name,rural_posthoc=site=="03",configuration=m,auroc=auroc,delta_vs_full=auroc-full))
    paired=read_csv("results/figure_3_paired_replays.csv");b=[]
    for site,name in SITES.items():
        for loss in ("25","75"):
            q=[single(paired,site=site,case=f"loss{loss}_{seed}") for seed in SEEDS]
            da=[float(r["adaptive_auroc"])-float(r["fixed_auroc"]) for r in q]
            dp=[float(r["adaptive_ap"])-float(r["fixed_ap"]) for r in q]
            b.append(dict(site=site,grid=name,rural_posthoc=site=="03",loss_pct=loss,seeds=len(q),eligible_pct=100*mean_float(q,"eligible_fraction"),
                          mae_reduction_pct=mean((1-float(r["adaptive_mae"])/float(r["fixed_mae"]))*100 for r in q),
                          delta_auroc_mean=mean(da),delta_auroc_sample_sd=stdev(da),delta_ap_mean=mean(dp),delta_ap_sample_sd=stdev(dp),ap_wins=sum(x>0 for x in dp)))
    return a,b


def table_v():
    raw=read_csv("results/table_V_operating_fold_counts.csv");a=[];b=[]
    reference=read_csv("results/table_II.csv")
    for site,name in SITES.items():
        for budget in ("1","5"):
            r=[single(raw,site=site,case="clean",fold=str(f),predictor="adaptive",budget=budget) for f in range(1,7)]
            tp,fp,pos,neg=(total(r,k) for k in ("tp","fp","pos","neg"))
            recall,fpr=tp/pos,fp/neg
            old=single(reference,site=site,mode="receiver",pressure="clean",arm="A1",policy=f"C1_{budget}")
            require(math.isclose(recall,float(old["recall"]),abs_tol=1e-9) and math.isclose(fpr,float(old["fpr"]),abs_tol=1e-9),f"Table V(A) summary changed: {site}/{budget}")
            a.append(dict(site=site,grid=name,threshold="Strict" if budget=="1" else "Reference",covered_silent_attack_s=total(r,"back"),eligible_silent_attack_s=total(r,"blind"),added_normal_s=total(r,"added_normal"),sustained_recall_pct=100*recall,normal_fpr_pct=100*fpr))
        for predictor,arm in (("fixed","BRF30"),("adaptive","A1")):
            per_seed=[]
            for seed in SEEDS:
                r=[single(raw,site=site,case=f"loss25_{seed}",fold=str(f),predictor=predictor,budget="1") for f in range(1,7)]
                per_seed.append((total(r,"tp")/total(r,"pos"),total(r,"fp")/total(r,"neg")))
            rec,fp=(mean(x[i] for x in per_seed) for i in (0,1))
            old=single(reference,site=site,mode="receiver",pressure="loss25",arm=arm,policy="C1_1")
            require(math.isclose(rec,float(old["recall"]),abs_tol=1e-9) and math.isclose(fp,float(old["fpr"]),abs_tol=1e-9),f"Table V(B) summary changed: {site}/{predictor}")
            b.append(dict(site=site,grid=name,rural_posthoc=site=="03",loss_pct=25,predictor=predictor,seeds=len(per_seed),sustained_recall_pct=100*rec,normal_fpr_pct=100*fp))
    return a,b


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"generated"/"tables")
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    iia,iib=clock_tables();ranks=ranking_values();iva,ivb=table_iv();va,vb=table_v()
    panels={"table_II_A":iia,"table_II_B":iib,"table_III":table_iii(ranks),"table_IV_A":iva,"table_IV_B":ivb,"table_V_A":va,"table_V_B":vb}
    for n,r in panels.items():
        write_rows(args.output_dir/f"{n}.csv",r);print(f"[OK] {n}.csv: {len(r)} rows")


if __name__=="__main__":
    main()
