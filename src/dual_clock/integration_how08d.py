"""Passive replay and matched evaluation of the fixed dual-clock alarm."""
import argparse
from dataclasses import dataclass, replace
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results"
sys.path.insert(0, str(ROOT / "HOW-08C"))
from report_clock import compute, content, synchronized, system
from resume_study import notifications
from common import DeliveryCondition, apply_condition, event_data, outside_incidents, persist, read
from minimal_detector import HISTORY, changes, read_inputs, read_scores, standardized
from reference_coverage import cohort_info, metrics, normal_split

CFG = read(HERE / "protocol.json")
US = content.US
ARMS = ("M0", "M1", "M2", "M3", "R6")


@dataclass
class Evidence:
    """Q is support, S is lane score, I is the count of new consumed identities."""
    score: np.ndarray
    support: np.ndarray
    new: np.ndarray
    leader: np.ndarray

    @property
    def qualified(self):
        return self.support > 0

    def alarm(self, lower):
        return self.qualified & (self.score >= lower)


def cutoff(scores, cap):
    """Closed floating-point equivalent of exceeding the next excluded score."""
    at = len(scores) - 1 - min(cap, len(scores) - 1)
    return float(np.nextafter(np.partition(scores, at)[at], np.inf))


def union_cuts(content_evidence, process, budget):
    cap = int(np.floor(len(process.score) * budget))
    process_cut = float(np.nextafter(0., np.inf))
    report = process.alarm(process_cut)
    if report.sum() > cap:
        process_cut = cutoff(process.score, cap)
        report = process.alarm(process_cut)
    remaining = cap - int(report.sum())
    content_cut = cutoff(content_evidence.score[~report], remaining)
    assert (report | content_evidence.alarm(content_cut)).sum() <= cap
    return dict(content=content_cut, report=process_cut, budget_points=cap,
                process_points=int(report.sum()), content_points_remaining=remaining)


def padded_rows(rows, blocks, times):
    """Warm up only from the allowed causal block, up to the frozen history limit."""
    cut = changes(blocks) | np.r_[True, np.diff(times) != US]
    block_start = np.maximum.accumulate(np.where(cut, np.arange(len(times)), 0))
    segment_start = np.r_[True, (np.diff(rows) != 1) | cut[rows[1:]]]
    starts = rows[segment_start]
    pre = [np.arange(max(block_start[r], r-HISTORY+1), r) for r in starts]
    return np.union1d(rows, np.concatenate(pre)), block_start


def latest_cached(rec, rows, places, block_start, batch, score, valid, registry):
    """Carry computed scores only for the latest identity with a legal history."""
    size = len(registry["slot_names"])
    latest = np.full((len(batch.ticks), size), -1, dtype=np.int32)
    np.maximum.at(latest, (batch.row, batch.slot), np.arange(len(batch.row)))
    np.maximum.accumulate(latest, axis=0, out=latest)
    d = len(registry["names"])
    raw = np.zeros((len(rows), d), dtype=float)
    support = np.zeros_like(raw)
    if len(batch.row) == 0:
        return raw, support
    slots = {e["key"]: i for i, e in enumerate(rec.slots)}
    coas = rec.coas[[slots[name] for name in registry["slot_names"]]]
    order, starts, w = (registry[k] for k in ("order", "starts", "weight"))
    anchor = batch.time - np.rint(batch.lag * US).astype(np.int64)
    for i in range(0, len(rows), 256):
        chunk = slice(i, i+256)
        rows_now = rows[chunk]
        last = latest[places[chunk]]
        idx = np.maximum(last, 0)
        session, known = rec.sessions.at(coas, rec.times[rows_now, None])
        floor = rec.times[np.maximum(block_start[rows_now], rows_now-HISTORY+1)]
        ok = (last >= 0) & valid[idx] & known & (session["state"] == 1)
        ok &= (session["epoch"] == batch.epoch[idx]) & (anchor[idx] >= floor[:, None])
        mass = ok * w
        contribution = np.where(ok, np.maximum(score[idx]-1., 0.), 0.) * w
        raw[chunk] = np.add.reduceat(contribution[:, order], starts, axis=1, dtype=float)
        support[chunk] = np.add.reduceat(mass[:, order], starts, axis=1, dtype=float)
    return raw, support


class ContentModel:
    def __init__(self, fold, recordings, bank):
        rec, blocks, normal, nb, _, nt, _, train, _, accept, fit, self.registry = recordings
        ref_path = ROOT / "HOW-06R6/results" / f"Reference_Fit_{fold}.npz"
        with np.load(ref_path, allow_pickle=False) as source:
            self.reference = {"persistence": {k.split("|", 1)[1]: source[k]
                              for k in source.files if k.startswith("persistence|")}}
        train_batch = content.receipt_batch(rec, blocks, train, fit, self.registry, accept)
        self.tree = content.Quantiles(train_batch, self.registry["sem"])
        del train_batch
        registry = self.registry
        types = np.array([s.split("|")[0] for s in registry["sem"][registry["order"][registry["starts"]]]])
        cached, instant, _ = self.project(normal, nb, bank, nt)
        self.banks = dict(M0=content.tails(*cached, types), M1=content.tails(*instant, types))

    def project(self, rec, blocks, rows, transform):
        context, floor = padded_rows(rows, blocks, rec.times)
        places = np.searchsorted(context, rows)
        batch = content.receipt_batch(rec, blocks, context, transform, self.registry)
        quantile = self.tree.score(batch)
        shared = np.isfinite(quantile) & np.isfinite(content.persistence(batch, self.reference))
        cache = latest_cached(rec, rows, places, floor, batch, quantile, shared, self.registry)
        row = np.full(len(context), -1, dtype=np.int64)
        row[places] = np.arange(len(rows))
        batch_rows = row[batch.row]
        current = (batch_rows >= 0) & shared
        instant = content.aggregate(replace(batch, row=batch_rows, ticks=batch.ticks[places]),
                                    quantile, self.registry, current)[:2]
        counts = np.bincount(batch_rows[current], minlength=len(rows))
        return cache, instant, counts

    def evaluate(self, rec, blocks, rows, transform):
        cache, instant, new = self.project(rec, blocks, rows, transform)
        lanes = {}
        for k, (raw, support) in zip(("M0", "M1"), (cache, instant), strict=True):
            score = content.map_tail(raw, support, self.banks[k])
            leader = np.where(support > 0, score, -1.).argmax(axis=1)
            has_data = (support > 0).any(axis=1)
            lanes[k] = Evidence(score.max(axis=1), support.mean(axis=1), new, np.where(has_data, leader, -1))
        return lanes

    def r6(self, rec, blocks, rows, transform):
        batch = read_inputs(rec, blocks, rows, transform, ("persistence",))
        z, *_ = standardized(batch, "persistence", self.reference)
        local, support = read_scores(z, batch, self.registry)
        new = (batch.fresh & np.isfinite(z)).sum(axis=1)
        return Evidence(local.max(axis=1), support.mean(axis=1), new, local.argmax(axis=1))


def report_evidence(score, completed, commits, values):
    leader = system(values)[1]
    return Evidence(score, completed.mean(axis=1), commits.sum(axis=1), leader)


def onset_branch(time, content_active, report_active, start_us, delay_s):
    if delay_s is None:
        return None
    target = start_us + round(delay_s * US)
    row = np.searchsorted(time, target)
    nearby = np.array([max(0, row-1), min(row, len(time)-1)])
    pick = nearby[np.argmin(np.abs(time[nearby]-target))]
    assert abs(time[pick]-target) <= 1 and (content_active[pick] or report_active[pick])
    if content_active[pick] and report_active[pick]:
        return "both"
    return "content" if content_active[pick] else "report"


def assess(rec, rows, normal, active, score, threshold, coverage, mixed):
    t = rec.times[rows]
    numeric = score if score is not None else active.astype(float)
    result = metrics(rec, rows, numeric, threshold if score is not None else .5, mixed)
    if score is None:
        for k in ("ap", "auroc", "threshold"):
            result.pop(k, None)
    starts, emitted = notifications(t, active, CFG["notification_gap_s"])
    detected = metrics(rec, rows, emitted.astype(float), .5, mixed) if mixed else {}
    result.update(raw_onsets=int(starts.sum()), normal_raw_onsets=int((normal & starts).sum()),
                  notifications=int(emitted.sum()), normal_notifications=int((normal & emitted).sum()),
                  normal_notification_per_h=float((normal & emitted).sum()*3600 / normal.sum()),
                  online_seconds=int(active.sum()), evidence_coverage=float(coverage.mean()),
                  evidence_insufficient=float((~coverage).mean()))
    return result, detected.get("event_results", []), starts, emitted


def run(fold):
    records = content.recordings(fold)
    rec, blocks, normal, nb, nr, nt, _, _, val, _, fit, registry = records
    is01 = fold != "02"
    r6_path = ROOT / "HOW-06R6/results" / f"Score_Timelines_{fold}.npz"
    r6_trace = np.load(r6_path, allow_pickle=False)
    r6_prefix = "B0/" if is01 else ""
    if is01:
        _, split = normal_split(normal)
        bank = np.r_[split["C2"], split["C1"]]
        cdir = ROOT / "HOW-08C/results"
        history = read(cdir / f"qualification_{fold}.json")
        historical = np.load(cdir / f"qualification_trace_{fold}.npz", allow_pickle=False)
        prior = read(ROOT / "HOW-08B/results" / f"factorial_{fold}.json")
    else:
        cal = nr["calibration"]
        bank, nr["calibration"] = np.split(cal, [len(cal)//2])
    model = ContentModel(fold, records, bank)
    print(f"{fold} fitted shared content and matched normal scoring banks", flush=True)
    eligible = np.isfinite(fit[2]) & (rec.confirmed_group_coas > 0)
    keys = [s["key"] for s, enabled in zip(rec.slots, eligible, strict=True) if enabled]
    groups = np.unique(rec.confirmed_group_coas[eligible])
    thresholds = {}
    traces = {}
    results = {}
    delivery = {}
    checks = {}

    def evaluate(name, view, segment, rows, transform, mixed):
        time = view.times[rows]
        lanes = model.evaluate(view, segment, rows, transform)
        if is01:
            np.testing.assert_array_equal(historical[name + "/time"], time)
            address = name + "/A1B1C0/score"
            if address in historical:
                np.testing.assert_array_equal(historical[address], lanes["M1"].score)
                lanes["M1"].score = historical[address]
                checks[name+"/M1"] = "exact saved score"
            p = report_evidence(historical[name+"/L/score"], historical[name+"/scoreable"],
                                historical[name+"/L_slots_missed"], historical[name+"/source_individual"])
            traces[name+"/report_gate"] = historical[name+"/Q"].mean(axis=1)
            traces[name+"/absolute_missed"] = historical[name+"/K/score"]
            known = np.isfinite(historical[name+"/peer_background"])
            traces[name+"/report_background_known"] = known.mean(axis=1)
            report_names = historical["source_names"]
            for k in ("K", "R", "R_clear", "L"):
                traces[name+"/"+k+"/score"] = historical[name+"/"+k+"/score"]
        else:
            clock = compute(view, rows, transform, keys, groups, qualified=True)
            q = clock.qualification
            p = report_evidence(system(clock.individual)[0], q["completed"], q["commits"], clock.individual)
            traces[name+"/report_gate"] = q["opportunity"].mean(axis=1)
            traces[name+"/report_background_known"] = q["known"].mean(axis=1)
            traces[name+"/absolute_missed"] = system(clock.absolute)[0]
            report_names = clock.names
        lanes["M2"] = p
        base_time = r6_prefix+name+"/time"
        if base_time in r6_trace:
            take = np.searchsorted(r6_trace[base_time], time)
            np.testing.assert_array_equal(r6_trace[base_time][take], time)
            base_score = r6_trace[r6_prefix+name+"/score"][take]
            base_support = r6_trace[r6_prefix+name+"/support"][take]
            lanes["R6"] = Evidence(base_score, base_support, np.full(len(time), -1), np.full(len(time), -1))
        elif is01 and name+"/R6/score" in historical:
            base = model.r6(view, segment, rows, transform)
            np.testing.assert_array_equal(historical[name+"/R6/score"], base.score)
            lanes["R6"] = base
        else:
            lanes["R6"] = model.r6(view, segment, rows, transform)

        if name == "calibration":
            assert (view.labels[rows] == 0).all()
            budget = CFG["calibration_budget"]
            cap = int(np.floor(len(rows)*budget))
            thresholds.update({k: cutoff(lanes[k].score, cap) for k in ("M0", "M1", "R6")})
            thresholds["M3"] = union_cuts(lanes["M1"], p, budget)
            thresholds["M2"] = thresholds["M3"]["report"]
            if is01:
                assert thresholds["M1"] == history["cuts"]["A1B1C0"]
                assert thresholds["R6"] == history["cuts"]["R6"]
                assert thresholds["M2"] == history["cuts"]["L"]
        a = lanes["M1"].alarm(thresholds["M3"]["content"])
        b = p.alarm(thresholds["M3"]["report"])
        traces[name+"/joint_content"] = a
        traces[name+"/joint_report"] = b
        traces[name+"/communication_availability_indication"] = traces[name+"/absolute_missed"] > 0
        active = {k: lanes[k].alarm(thresholds[k]) for k in ARMS if k != "M3"}
        active["M3"] = a | b
        traces[name+"/time"] = time
        traces[name+"/device_names"] = registry["names"]
        traces[name+"/report_names"] = report_names
        normal_mask = (view.labels[rows] == 0)
        if mixed:
            normal_mask &= outside_incidents(event_data(view.meta["scene"], view.meta["run"]))(time)
        traces[name+"/normal_mask"] = normal_mask
        traces[name+"/labels"] = view.labels[rows]
        encounter = {}
        for k in ARMS:
            e = lanes.get(k)
            adequate = e.qualified if e is not None else lanes["M1"].qualified | p.qualified
            summary, notice, starts, emitted = assess(view, rows, normal_mask, active[k],
                e.score if e is not None else None, thresholds[k], adequate, mixed)
            if e is not None:
                for col in ("score", "support", "new", "leader"):
                    traces[f"{name}/{k}/{col}"] = getattr(e, col)
            for col, signal in (("active", active[k]), ("starts", starts), ("notify", emitted), ("qualified", adequate)):
                traces[f"{name}/{k}/{col}"] = signal
            encounter[k] = dict(raw=summary, notification_events=notice)
            if is01 and name.startswith("paired_") and k in ("M1", "R6"):
                old = history["scenarios"][name]["arms"]["A1B1C0" if k=="M1" else k]["raw"]
                assert summary["normal_fpr"] == old["normal_fpr"]
                assert summary["event_results"] == old["event_results"]
                checks[f"{name}/{k}"] = "exact saved event results and occupancy"
        events = {}
        if mixed:
            for event, full, early in content.event_windows(view, rows):
                def event_lane(k):
                    x = encounter[k]
                    raw = next(y for y in x["raw"]["event_results"] if y["event_id"] == event["id"])
                    notice = next(y for y in x["notification_events"] if y["event_id"] == event["id"])
                    return dict(delay_s=raw["delay_seconds"], early=raw["deadline_detected"], detected=raw["detected"],
                                notify_delay_s=notice["delay_seconds"], notify_early=notice["deadline_detected"])
                bits = np.flatnonzero(early)
                start = round(event["start"]*US)
                joint = next(x for x in encounter["M3"]["raw"]["event_results"] if x["event_id"] == event["id"])
                role = onset_branch(time, a, b, start, joint["delay_seconds"] if joint["detected"] else None)
                events[event["id"]] = dict(start_us=start, end_us=round(event["end"]*US),
                    name=event["description"], arms={k: event_lane(k) for k in ARMS},
                    joint_onset_branch=role, content_only_ticks=int((a[bits]&~b[bits]).sum()),
                    report_only_ticks=int((b[bits]&~a[bits]).sum()), both_ticks=int((a[bits]&b[bits]).sum()),
                    content_tick_coverage=float(lanes["M1"].qualified[bits].mean()),
                    report_tick_coverage=float(p.qualified[bits].mean()),
                    content_opportunity_support=float(lanes["M1"].support[bits].mean()),
                    report_source_coverage=float(p.support[bits].mean()))
        results[name] = dict(arms=encounter, events=events, ticks=len(rows),
            report_gate=float(traces[name+"/report_gate"].mean()),
            content_opportunity=float(lanes["M1"].support.mean()), report_source_coverage=float(p.support.mean()),
            neither_tick=float((~lanes["M1"].qualified & ~p.qualified).mean()))
        print(f"{fold} {name}", flush=True)

    for name, view, segment, rows, transform in (
        ("calibration", normal, nb, nr["calibration"], nt),
        ("confirmation", normal, nb, nr["confirmation"], nt),
        ("development", rec, blocks, val, fit),
    ):
        evaluate(name, view, segment, rows, transform, name == "development")
    if is01:
        for s in prior["stress"]:
            params = s["delivery"]
            view, meta = apply_condition(rec, blocks, DeliveryCondition("time-block", params["level"],
                                          params["seed"], params["block_seconds"]), val)
            assert params == meta
            name = f"paired_{params['seed']}"
            delivery[name] = meta
            evaluate(name, view, blocks, val, fit, True)
        view, meta = synchronized(normal, groups)
        assert meta == history["synchronized"]
        delivery["synchronized"] = meta
        evaluate("synchronized", view, nb, nr["confirmation"], nt, False)
    r6_trace.close()
    if is01:
        historical.close()
    else:
        original = read(ROOT / "HOW-08B/results/factorial_02.json")
        thresholds["R6_original"] = original["thresholds"]["R6"]
        results["R6_original_02"] = dict(arms={"R6": {
            "raw": original["metrics"]["development"]["R6"],
            "notification_events": []
        }})
    np.savez_compressed(OUT / f"dual_clock_trace_{fold}.npz", **traces)
    persist(OUT / f"dual_clock_{fold}.json", dict(fold=fold, thresholds=thresholds, matched_traces=checks,
        calibration=cohort_info(normal, nr["calibration"]), bank=cohort_info(normal, bank),
        confirmation=cohort_info(normal, nr["confirmation"]), quantile_types=len(model.tree.models),
        results=results, delivery=delivery))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fold", choices=("A", "B", "02"), required=True)
    run(p.parse_args().fold)
