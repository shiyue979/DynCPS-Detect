#!/usr/bin/env python3
"""Audit the frozen manifests and recompute reported summaries from archived CSVs.

Read-only verification of frozen splits and recorded results.
Python 3.10+ standard library; --check-npz requires NumPy.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITES = {"01-Basic": (27, 28), "02-Semiurban": (35, 39), "03-Rural": (36, 36)}
SEEDS = (11, 23, 37, 53, 71)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def tokens(value):
    return {x.strip() for x in re.split(r"[|,;]+", value.replace("(benign event)", "")) if x.strip()}


def single(rows, **criteria):
    found = [r for r in rows if all(r.get(k) == v for k, v in criteria.items())]
    require(len(found) == 1, f"Expected one matching row for {criteria}; got {len(found)}")
    return found[0]


def close(actual, expected, digits, context):
    require(math.isfinite(actual) and abs(round(actual, digits) - expected) < 1e-9,
            f"{context}: got {actual}, expected {expected} at {digits} decimals")


def audit_manifests():
    groups12 = read_csv("splits/01_02_Event_Group_Manifest.csv")
    roles12 = read_csv("splits/01_02_Nested_CV_Manifest.csv")
    for site, (expected_groups, expected_events) in SITES.items():
        rural = site == "03-Rural"
        groups = read_csv("splits/03_Rural_Groups.csv") if rural else [r for r in groups12 if r["site"] == site]
        roles = read_csv("splits/03_Rural_Nested_CV_Roles.csv") if rural else [r for r in roles12 if r["site"] == site]
        group_folds = {}
        event_groups = defaultdict(set)
        for row in groups:
            group = row["group" if rural else "group_id"]
            fold = int(row["outer" if rural else "recommended_fold"])
            require(fold in range(1, 7), f"{site}: invalid group fold {fold}")
            require(group not in group_folds or group_folds[group] == fold, f"{site}: conflicting fold for {group}")
            group_folds[group] = fold
            for event in tokens(row["events" if rural else "event_id"]):
                event_groups[event].add(group)
        require(len(group_folds) == expected_groups and len(event_groups) == expected_events,
                f"{site}: unexpected group/event counts")
        require(all(len(g) == 1 for g in event_groups.values()), f"{site}: event appears in multiple groups")
        by_role = {}
        for row in roles:
            o, i = int(row["outer_fold"]), int(row["inner_fold"])
            role = row["role"]
            k = (o, i, role)
            require(k not in by_role, f"{site}: duplicate role {k}")
            by_role[k] = tokens(row["group_ids"])
        expected = {(o, 0, role) for o in range(1, 7) for role in ("outer_refit", "outer_evaluation")}
        expected |= {(o, i, role) for o in range(1, 7) for i in range(1, 4) for role in ("inner_train", "inner_validation")}
        require(set(by_role) == expected, f"{site}: incomplete or unexpected CV roles")
        all_groups = set(group_folds)
        for o in range(1, 7):
            test = by_role[o, 0, "outer_evaluation"]
            train = by_role[o, 0, "outer_refit"]
            require(test == {g for g, f in group_folds.items() if f == o} and train == all_groups - test,
                    f"{site} fold {o}: role assignments disagree with outer fold manifest")
            val_seen = set()
            for i in range(1, 4):
                tr = by_role[o, i, "inner_train"]
                va = by_role[o, i, "inner_validation"]
                require(tr and va and not tr & va and tr | va == train and not (tr | va) & test,
                        f"{site} fold {o}/{i}: invalid nested group partition")
                require(not va & val_seen, f"{site} fold {o}: overlapping inner validation assignments")
                val_seen |= va
            require(val_seen == train, f"{site} fold {o}: inner validation groups do not cover outer train")
        print(f"[PASS] {site}: {len(group_folds)} groups, {len(event_groups)} events, 6 outer / 18 inner group partitions")


def audit_indices():
    try:
        import numpy as np
    except ImportError as exc:
        raise ValueError("--check-npz requires NumPy; install it in a local Python environment") from exc
    for name in ("01_Basic_Indices.npz", "02_Semiurban_Indices.npz", "03_Rural_Indices.npz"):
        with np.load(ROOT / "splits" / name, allow_pickle=False) as z:
            n = len(z["time"])
            require(set(map(int, np.unique(z["outer_group_fold"]))) == set(range(1, 7)), f"{name}: missing fold")
            def check_index(key, owner_key, owner):
                x = z[key]
                require(x.ndim == 1 and x.dtype.kind in "iu" and len(x) > 0,
                        f"{name}: invalid index array {key}")
                require(int(x.min()) >= 0 and int(x.max()) < n and len(np.unique(x)) == len(x),
                        f"{name}: duplicate or out-of-range index in {key}")
                require(z[owner_key].shape == (n,) and np.all(z[owner_key][x] == owner),
                        f"{name}: ownership mismatch for {key}")
                return x
            for o in range(1, 7):
                p = f"o{o:02d}"
                tr = check_index(p + "_outer_refit", p + "_owner", 0)
                te = check_index(p + "_outer_evaluation", p + "_owner", 1)
                require(not np.intersect1d(tr, te).size, f"{name}: outer overlap {p}")
                for i in range(1, 4):
                    q = f"{p}_i{i:02d}"
                    a = check_index(q + "_inner_train", q + "_owner", 0)
                    b = check_index(q + "_inner_validation", q + "_owner", 1)
                    both = np.union1d(a, b)
                    require(not np.intersect1d(a, b).size and not np.intersect1d(both, te).size
                            and not np.setdiff1d(both, tr).size,
                            f"{name}: nested row intersection or out-of-pool row in {q}")
            # Separate normal recordings must also have disjoint fit/bank/cal/confirmation indices.
            if "normal_fit" in z.files:
                seen = np.array([], dtype=np.int64)
                for role in ("fit", "bank", "calibration", "confirmation"):
                    x = z["normal_" + role]
                    require(x.ndim == 1 and x.dtype.kind in "iu" and len(x) > 0, f"{name}: invalid normal span {role}")
                    require(int(x.min()) >= 0 and int(x.max()) < len(z["normal_time"]) and len(np.unique(x)) == len(x)
                            and not np.intersect1d(seen, x).size, f"{name}: normal span overlap or invalid index")
                    seen = np.union1d(seen, x)
        print(f"[PASS] {name}: row indices, ownership, outer/inner disjointness")


def audit_metrics():
    a = read_csv("results/clock_replays_by_seed.csv")
    totals = {}
    site_expected = {
        "C": [(18, 13, 12, 58), (29, 23, 17, 64), (28, 19, 14, 82)],
        "P": [(18, 13, 13, 0), (29, 14, 14, 0), (28, 16, 16, 0)],
        "OR": [(18, 17, 17, 58), (29, 27, 23, 64), (28, 26, 23, 82)],
    }
    for arm, expected in {"C": (75, 55, 43, 204), "P": (75, 43, 43, 0), "OR": (75, 70, 63, 204)}.items():
        rows = [single(a, site=str(s), case="clean", arm=arm) for s in range(1, 4)]
        require([tuple(int(r[k]) for k in ("events", "hits", "early", "notices")) for r in rows] == site_expected[arm],
                f"Table II: {arm} per-grid counts disagree with manuscript")
        tally = tuple(sum(int(r[k]) for r in rows) for k in ("events", "hits", "early", "notices"))
        require(tally == expected, f"Table II: {arm} {tally} != {expected}")
        if arm in ("C", "OR"):
            require(all(int(r["diff"]) == 0 for r in rows), f"{arm}: archived normal notification timestamp difference")
        require(sum(int(r["normal_s"]) for r in rows) == 81624, f"{arm}: normal denominator mismatch")
        totals[arm] = tally
    t2 = [r for r in read_csv("results/table_II.csv") if r["pressure"] == "clean" and r["mode"] == "receiver" and r["arm"] == "Tier1" and r["policy"] == "native"]
    require(tuple(sum(int(round(float(r[k]))) for r in t2) for k in ("events", "hits", "early_hits", "normal_notices")) == totals["OR"], "Table II cross-check differs from clock archive")
    print("[PASS] Table II: C 55/75 -> union 70/75; early 43 -> 63; normal notices 204 = 204 (archived timestamp diff=0)")

    t3 = read_csv("results/table_III.csv")
    for site, expected_auc, expected_ap in (("01", .7874, .4647), ("02", .7676, .5183), ("03", .4656, .3192)):
        row = single(t3, site=site, pressure="clean", mode="receiver", arm="A1")
        close(float(row["operational_auroc"]), expected_auc, 4, f"Table III {site} AUROC")
        close(float(row["operational_aupr"]), expected_ap, 4, f"Table III {site} AP")
        print(f"[PASS] Table III {site}: AUROC {expected_auc:.4f}, AP {expected_ap:.4f} (archived ranking summaries)")

    b = read_csv("results/normal_prediction_by_seed.csv")
    c = read_csv("results/sustained_interventions_by_seed.csv")
    pairs = read_csv("results/figure_3_paired_replays.csv")
    want = {(f"{site:02d}", f"loss{loss}_{seed}") for site in range(1, 4) for loss in (25, 75) for seed in SEEDS}
    keys = [(r["site"], r["case"]) for r in pairs]
    require(len(keys) == 30 and set(keys) == want, "Fig. 3: duplicate or missing site/loss/seed pairs")
    wins = [0, 0, 0]
    cell = defaultdict(list)
    for r in pairs:
        site, case = r["site"], r["case"]
        loss, seed = case.split("_")
        require(r["loss_pct"] == loss[4:] and r["seed"] == seed and r["rural_posthoc"] == str(site == "03").lower(),
                f"Fig. 3: incorrect replay labels for {site} {case}")
        x = single(b, site=site, case=case, support="within")
        y = single(c, site=str(int(site)), case=case, arm="Fixed")
        for output, source, key in (("eligible_fraction", x, "coverage"), ("fixed_mae", x, "fixed"), ("adaptive_mae", x, "adaptive"),
                                    ("fixed_auroc", y, "auc"), ("adaptive_auroc", y, "auc_full"), ("fixed_ap", y, "ap"), ("adaptive_ap", y, "ap_full")):
            require(math.isclose(float(r[output]), float(source[key]), abs_tol=1e-12), f"Fig. 3: {site} {case} {output} differs from source")
        mae = (1 - float(r["adaptive_mae"]) / float(r["fixed_mae"])) * 100
        da = float(r["adaptive_auroc"]) - float(r["fixed_auroc"])
        dp = float(r["adaptive_ap"]) - float(r["fixed_ap"])
        for value, col in ((mae, "mae_reduction_pct"), (da, "delta_auroc"), (dp, "delta_ap")):
            require(math.isclose(value, float(r[col]), abs_tol=1e-8), f"Fig. 3: {site} {case} invalid {col}")
        wins[0] += mae > 0
        wins[1] += dp > 0
        wins[2] += da > 0
        cell[site, r["loss_pct"]].append((mae, dp, da, float(r["eligible_fraction"]) * 100))
    require(wins == [30, 15, 20], f"Fig. 3: unexpected win counts {wins}")
    expected = {("01", "25"): (81.2, 5.42, 0), ("01", "75"): (30.0, 13.69, 2),
                ("02", "25"): (80.9, 45.00, 5), ("02", "75"): (30.1, 46.86, 3),
                ("03", "25"): (80.8, 39.56, 4), ("03", "75"): (29.8, 53.81, 1)}
    ranking_expected = {
        ("01", "25"): (-.0039, .0116, -.0160, .0220),
        ("01", "75"): (-.0001, .0290, -.0190, .0365),
        ("02", "25"): (.0310, .0249, .0361, .0202),
        ("02", "75"): (.0028, .0213, .0145, .0294),
        ("03", "25"): (.0071, .0139, .0046, .0131),
        ("03", "75"): (.0119, .0079, -.0097, .0131),
    }
    for key, (coverage, mae, ap_wins) in expected.items():
        rows = cell[key]
        require(len(rows) == 5 and sum(x[1] > 0 for x in rows) == ap_wins, f"Table IV(B): wrong AP wins {key}")
        close(statistics.mean(x[0] for x in rows), mae, 2, f"Table IV(B) MAE {key}")
        close(statistics.mean(x[3] for x in rows), coverage, 1, f"Table IV(B) eligibility {key}")
        auc_mean, auc_sd, ap_mean, ap_sd = ranking_expected[key]
        for col, mean, sd, name in ((2, auc_mean, auc_sd, "AUROC"), (1, ap_mean, ap_sd, "AP")):
            close(statistics.mean(x[col] for x in rows), mean, 4, f"Table IV(B) delta {name} mean {key}")
            close(statistics.stdev(x[col] for x in rows), sd, 4, f"Table IV(B) delta {name} sample SD {key}")
    print("[PASS] Fig. 3 / Table IV(B): all 30 matched rows, MAE wins 30/30, AP wins 15/30, AUROC wins 20/30; all six site-loss summaries")

    f5 = read_csv("results/figure_5.csv")
    event = single(read_csv("results/event_02_per_event_metrics.csv"), event="34", case="clean", mode="receiver", arm="A1", budget="1")
    sustained = [float(r["A1"]) for r in f5 if r["sustained"] in ("1", "True", "true", "1.0") and r["A1"] not in ("", "nan", "NaN")]
    cut = float(f5[0]["A1_cut"])
    close(float(event["auroc"]), .8783, 4, "Fig. 5 event AUROC")
    close(max(sustained), 1.78, 2, "Fig. 5 peak")
    close(cut, 3.34, 2, "Fig. 5 cutoff")
    require(len(sustained) == 820 and not any(x > cut for x in sustained), "Fig. 5: sustained count or strict activation mismatch")
    print("[PASS] Fig. 5: 820 sustained scores, 0 strict activations; archived AUROC 0.8783; peak 1.78, cut 3.34")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-npz", action="store_true", help="also audit binary row-index arrays (NumPy required)")
    args = parser.parse_args()
    try:
        audit_manifests()
        audit_metrics()
        if args.check_npz:
            audit_indices()
    except (ValueError, KeyError, OSError, IndexError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    if not args.check_npz:
        print("[INFO] Binary index audit not requested; run with --check-npz and NumPy to check row arrays.")
    print("[PASS] Requested archive checks completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
