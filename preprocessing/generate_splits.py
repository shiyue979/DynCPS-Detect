"""Build event-grouped nested CV from frozen S01 metadata. No model scores are read."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "HOW-S01"))
from splits import DATA, INDEX, US, digest, dump, historical, read, save, timeline

PREFIX = "HOW-S10-A_"
CFG = read(HERE / "boundary_config.json")
KINDS = ("ArpSpoof", "Control&Freeze", "DriftOff", "Industroyer")
SITES = ("01-Basic", "02-Semiurban")
STARTUP = CFG["routine_warmup_seconds"]
HISTORY = max(STARTUP, CFG["feature_history_seconds"] + CFG["history_points"] - 1)
EDGE = CFG["delivery_edge_seconds"]


@dataclass
class Group:
    start: int
    stop: int
    left: int
    right: int
    events: list


def spans(values):
    cuts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, len(values)]
    return zip(cuts[:-1], cuts[1:], strict=True)


def inventory(site, run, raw_root, frozen):
    time, labels, target, event_code, edge, events = timeline(site, run)
    key = f"{site}/{run}"
    assert events == frozen["events"][key]
    assert int(edge.sum()) == frozen["sources"][key]["boundary_disagreements"]
    source = DATA / site / run
    for name, sha in frozen["sources"][key]["sha256"].items():
        assert digest(source / name) == sha, (source, name)
    raw_sha = None
    if raw_root is not None:
        path = raw_root / site / site / "ipal" / run / "events.json"
        raw = {str(item["id"]): item for item in read(path)}
        with INDEX.open(encoding="utf-8-sig", newline="") as source_index:
            expected_description = {r["id"]: r["description"] for r in csv.DictReader(source_index)
                                    if r["dataset"] == site and r["split"] == run}
        assert set(raw) == {event["id"] for event in events}
        for event in events:
            item = raw[event["id"]]
            assert item["description"] == expected_description[event["id"]]
            for field in ("start", "end", "recovery"):
                actual = round(item[field] * US) if item.get(field) is not None else None
                assert actual == event[field], (key, event["id"], field)
        raw_sha = digest(path)
    sustained = np.zeros(len(time), bool)
    for code, event in enumerate(events):
        owned = np.flatnonzero(event_code == code)
        attack = (event_code == code) & (target == 1)
        late = attack & (time > event["start"] + CFG["sustained_after_seconds"] * US)
        sustained |= late
        lo, hi = int(owned[0]), int(owned[-1]) + 1
        recovery = (time > event["end"]) & (time <= (event["recovery"] or event["end"]))
        event.update(code=code, protected_start=lo, protected_stop=hi,
                     duration_s=(event["end"] - event["start"]) / US, attack_s=int(attack.sum()),
                     sustained_s=int(late.sum()), recovery_s=int(recovery.sum()),
                     recovery_start_us=event["end"] if event["recovery"] is not None else None,
                     first_attack_row=int(np.flatnonzero(attack)[0]) if attack.any() else None)
    return time, target, event_code, sustained, events, raw_sha


def make_groups(events, n):
    groups = []
    ordered = sorted(events, key=lambda event: event["protected_start"])
    for event in ordered:
        lo, hi = event["protected_start"], event["protected_stop"]
        left, right = max(0, lo - HISTORY), min(n, hi + EDGE)
        if groups and left < groups[-1].right:
            group = groups[-1]
            group.right = max(group.right, right)
            group.events.append(event)
        else:
            groups.append(Group(0, n, left, right, [event]))
    for a, b in zip(groups, groups[1:]):
        a.stop = b.start = (a.right + b.left) // 2
    return groups, ordered


def allocation_matrix(groups, target):
    rows = []
    for group in groups:
        attacks = [e for e in group.events if e["attack_s"]]
        late = [e for e in attacks if e["sustained_s"]]
        count = Counter(e["class_name"] for e in late)
        rows.append([bool(late), len(attacks), len(late), sum(e["sustained_s"] for e in late),
                     np.count_nonzero(target[group.start + HISTORY:group.stop] == 0),
                     len(group.events) - len(attacks), *(count[k] for k in KINDS)])
    return np.array(rows, dtype=np.int64)


def distribute(matrix, selected, k, seed, restarts):
    """Balance metadata, prioritizing independent sustained groups and class diversity."""
    values = matrix[selected]
    if int(values[:, 0].sum()) < k:
        return None
    target = values.sum(0) / k
    scaled = values / np.maximum(1, target)
    weight = np.array([12, 2.5, 3, 4, 3, .8, 1.5, 1.5, 1.5, 1.5])
    target_scaled = target / np.maximum(1, target)
    rng = np.random.default_rng(seed)
    best = None
    for run in range(restarts):
        balance = np.zeros((k, scaled.shape[1]))
        labels = np.empty(len(selected), dtype=np.int8)
        order = np.lexsort((-(scaled @ weight + rng.uniform(0, 11, len(selected))), -values[:, 0]))
        for i in order:
            change = ((2 * (balance - target_scaled) + scaled[i]) * scaled[i]) @ weight
            fold = int(np.argmin(change + rng.uniform(0, .05, k)))
            balance[fold] += scaled[i]
            labels[i] = fold
        totals = np.stack([values[labels == i].sum(0) for i in range(k)])
        valid = totals[:, 0].min() > 0 and totals[:, 4].min() > 0
        if not valid:
            continue
        type_absences = (totals[:, 6:] == 0).sum()
        train_missing = ((values.sum(0)[6:] - totals[:, 6:] == 0) & (values.sum(0)[6:] > 0)).sum()
        key = (-int(totals[:, 0].min()), int(train_missing),
               float(np.sum((balance - target_scaled) ** 2 @ weight) + .25 * type_absences))
        if best is None or key < best[0]:
            best = key, labels.copy()
    if best is None:
        return None
    result = np.full(len(matrix), -1, dtype=np.int8)
    result[selected] = best[1]
    return result


def expand(groups, group_values, n):
    result = np.full(n, -1, dtype=np.int8)
    for group, value in zip(groups, group_values, strict=True):
        result[group.start:group.stop] = value
    return result


def geometry(owner, warm=HISTORY, end_guard=0):
    allow = np.zeros(len(owner), bool)
    for start, stop in spans(owner):
        if owner[start] >= 0 and start + warm < stop - end_guard:
            allow[start + warm:stop - end_guard] = True
    return allow


def roles_for(assignment, hold):
    return np.where(assignment < 0, -1, assignment == hold).astype(np.int8)


def count_support(owner, target, sustained, codes, groups, group_roles, warm=HISTORY):
    fit = geometry(owner, warm)
    stressed = geometry(owner, warm, EDGE)
    stats = {}
    for role in (0, 1, 2):
        own = owner == role
        if not own.any():
            continue
        eligible = own & fit
        gs = [g for g, r in zip(groups, group_roles, strict=True) if r == role]
        events = [e for g in gs for e in g.events if e["attack_s"]]
        positive = [e for e in events if (eligible[e["protected_start"]:e["protected_stop"]] &
                    sustained[e["protected_start"]:e["protected_stop"]]).any()]
        group_count = sum(any(e in positive for e in g.events) for g in gs)
        stats[role] = dict(
            total_s=int(own.sum()), replay_blocks=sum(owner[a] == role for a, b in spans(owner)),
            clean_purge_s=int((own & ~fit).sum()),
            clean_normal_purge_s=int((own & ~fit & (target == 0)).sum()),
            stress_extra_purge_s=int((own & fit & ~stressed).sum()),
            normal_s=int((eligible & (target == 0)).sum()),
            quiet_normal_s=int((eligible & (target == 0) & (codes < 0)).sum()),
            benign_events=sum(e["class_name"] == "Benign" for g in gs for e in g.events),
            attack_s=int((eligible & (target == 1)).sum()), sustained_s=int((eligible & sustained).sum()),
            attack_events=len(events), sustained_events=len(positive),
            attack_groups=sum(any(e["attack_s"] for e in g.events) for g in gs),
            sustained_groups=group_count,
            types="|".join(k for k in KINDS if any(e["class_name"] == k for e in positive)),
            type_count=len({e["class_name"] for e in positive}),
        )
    return stats


def inspect_folds(site, stage, outer, k, assignment, groups, target, sustained, codes, rows):
    if assignment is None:
        return False
    valid = True
    for fold in range(k):
        group_roles = roles_for(assignment, fold)
        role = expand(groups, group_roles, len(target))
        stats = count_support(role, target, sustained, codes, groups, group_roles)
        for index, name in enumerate(("fit", "holdout")):
            entry = stats[index]
            valid &= entry["sustained_s"] > 0 and entry["normal_s"] > 0
            rows.append(dict(site=site, stage=stage, candidate_k=k, outer_fold=outer,
                             fold=fold + 1, role=name, **entry))
    return valid


def csv_out(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def add_design(arrays, manifest, site, outer, inner, stage, group_roles, groups, target, sustained, codes):
    key = f"o{outer:02d}" + (f"_i{inner:02d}" if inner else "")
    owner = expand(groups, group_roles, len(target))
    clean = geometry(owner)
    stress = geometry(owner, HISTORY, EDGE)
    arrays[key + "_owner"] = owner
    arrays[key + "_group_role"] = group_roles
    arrays[key + "_clean"] = clean
    arrays[key + "_stress"] = stress
    support = count_support(owner, target, sustained, codes, groups, group_roles)
    for index, name in enumerate(("outer_refit", "outer_evaluation") if stage == "outer" else
                                 ("inner_train", "inner_validation")):
        eligible = (owner == index) & clean
        arrays[f"{key}_{name}"] = np.flatnonzero(eligible)
        starts = [a for a, b in spans(owner) if owner[a] == index]
        stops = [b for a, b in spans(owner) if owner[a] == index]
        arrays[f"{key}_{name}_replay_spans"] = np.array(list(zip(starts, stops, strict=True)), dtype=np.int64)
        stats = support[index]
        manifest.append(dict(site=site, stage=stage, outer_fold=outer, inner_fold=inner, role=name,
                             index_key=f"{key}_{name}", replay_key=f"{key}_{name}_replay_spans",
                             group_ids="|".join(f"G{i+1:02d}" for i in np.flatnonzero(group_roles == index)),
                             **stats))


def sample_rows(mask, n, rng, event=None):
    rows = np.flatnonzero(mask)
    if event is None:
        return np.sort(rng.choice(rows, n, replace=False))
    queues = [rng.permutation(rows[event[rows] == code]) for code in np.unique(event[rows])]
    positions = np.concatenate([np.arange(len(q)) for q in queues])
    return np.sort(np.concatenate(queues)[np.argsort(positions, kind="stable")[:n]])


def make_scale(arrays, ledger, site, outer, group_roles, groups, target, sustained, codes):
    fit = np.flatnonzero(group_roles == 0)
    attack = np.array([i for i in fit if any(e["attack_s"] for e in groups[i].events)])
    makeup = np.array([[sum(e["class_name"] == k for e in groups[i].events) for k in KINDS] for i in attack])
    mix = makeup.sum(0) / makeup.sum()
    for seed in CFG["scale_seeds"]:
        rng = np.random.default_rng(seed + outer * 1009)
        chosen = []
        pending = list(rng.permutation(len(attack)))
        while pending:
            totals = makeup[chosen].sum(0)
            def distance(item):
                proposed = totals + makeup[item]
                return (np.count_nonzero((mix > 0) & (proposed == 0)),
                        float(np.sum(np.abs(proposed / proposed.sum() - mix))))
            item = min(pending, key=distance)
            pending.remove(item)
            chosen.append(item)
        designs = []
        for fraction in CFG["scale_fractions"]:
            length = int(np.ceil(fraction * len(attack)))
            current = group_roles.copy()
            current[attack[chosen[length:]]] = -1
            owner = expand(groups, current, len(target))
            allow = geometry(owner) & (owner == 0)
            designs.append((fraction, length, current, owner, allow))
        shared_normal = np.logical_and.reduce([a for *_, a in designs]) & (target == 0)
        common_neg = np.flatnonzero(shared_normal)
        pos_budget = min(int(np.count_nonzero(a & sustained)) for *_, a in designs)
        for fraction, length, current, owner, allow in designs:
            key = f"o{outer:02d}_seed{seed}_p{round(100*fraction)}"
            positives = allow & sustained
            full_neg = allow & (target == 0)
            arrays[key + "_owner"] = owner
            arrays[key + "_positive_matched"] = sample_rows(positives, pos_budget, rng, codes)
            arrays[key + "_negative_matched"] = common_neg
            arrays[key + "_positive_natural"] = np.flatnonzero(positives)
            arrays[key + "_negative_natural"] = np.flatnonzero(full_neg)
            members = [e for i in np.flatnonzero(current == 0) for e in groups[i].events if e["attack_s"]]
            count = Counter(e["class_name"] for e in members)
            ledger.append(dict(site=site, outer_fold=outer, seed=seed, fraction=fraction, index_prefix=key,
                               train_groups=length, attack_events=len(members),
                               sustained_events=len(np.unique(codes[positives])),
                               matched_pos_s=pos_budget, matched_neg_s=len(common_neg),
                               natural_pos_s=int(positives.sum()), natural_neg_s=int(full_neg.sum()),
                               matched_sustained_events=len(np.unique(codes[arrays[key + "_positive_matched"]])),
                               attack_group_ids="|".join(f"G{i+1:02d}" for i in sorted(attack[chosen[:length]])),
                               **count))


def old_folds(site, time, target, codes, sustained, groups, frozen, compare):
    for direction in "AB":
        name = f"{site[:2]}-{direction}"
        old = ROOT / "HOW-S01/results" / f"{name}_split.npz"
        registered = frozen["folds"][name]
        assert digest(old) == registered["index_sha256"]
        with np.load(old) as base:
            owner = base["owner"]
            np.testing.assert_array_equal(base["time"], time)
            np.testing.assert_array_equal(base["label"], target)
            np.testing.assert_array_equal(base["event"], codes)
        if site.startswith("01"):
            raw, _, sha = historical(time, direction)
            np.testing.assert_array_equal(owner, raw)
            assert sha == registered["historical_index_sha256"]
        fit = geometry(owner, STARTUP)
        for role, role_name in enumerate(("train", "validation", "evaluation")):
            mask = owner == role
            valid = mask & fit
            events = set(codes[valid & (target == 1)])
            late = set(codes[valid & sustained])
            listed = {e["id"] for g in groups for e in g.events if e["code"] in events}
            assert listed == set(registered["roles"][role_name]["attack_events"])
            compare.append(dict(site=site, stage="legacy", candidate_k=2, outer_fold="",
                                fold=direction, role=role_name, total_s=int(mask.sum()),
                                clean_purge_s=int((mask & ~fit).sum()),
                                clean_normal_purge_s=int((mask & ~fit & (target == 0)).sum()),
                                normal_s=int((valid & (target == 0)).sum()),
                                quiet_normal_s=int((valid & (target == 0) & (codes < 0)).sum()),
                                attack_s=int((valid & (target == 1)).sum()), sustained_s=int((valid & sustained).sum()),
                                attack_events=len(events), sustained_events=len(late),
                                attack_groups=sum(any(e["code"] in events for e in g.events) for g in groups),
                                sustained_groups=sum(any(e["code"] in late for e in g.events) for g in groups)))


def run(out, raw_root):
    out.mkdir(parents=True, exist_ok=True)
    frozen = read(ROOT / "HOW-S01/results/event_split_manifest.json")
    assert digest(INDEX) == frozen["event_index_sha256"]
    event_rows, group_rows, compare, manifest, scale = [], [], [], [], []
    summary = {}
    for site in SITES:
        sources = {}
        arrays = {}
        for run in ("test", "train"):
            time, target, codes, sustained, events, raw_sha = inventory(site, run, raw_root, frozen)
            sources[run] = dict(raw_events_sha256=raw_sha, **frozen["sources"][f"{site}/{run}"])
            groups, ordered = make_groups(events, len(time))
            for i, group in enumerate(groups, 1):
                for e in group.events:
                    e["group_id"] = f"G{i:02d}" if run == "test" else f"N{i:02d}"
                    e["group_normal_s"] = int((target[group.start + HISTORY:group.stop] == 0).sum())
                    e["group_quiet_normal_s"] = int((codes[group.start + HISTORY:group.stop] < 0).sum())
                    e["history_required_s"] = HISTORY
                    e["history_available_to_protected_start_s"] = e["protected_start"] - group.start
                    near_start = max(group.start + HISTORY, e["protected_start"] - 600)
                    near_stop = min(group.stop, e["protected_stop"] + 600)
                    e["local_quiet_before_s"] = int((codes[near_start:e["protected_start"]] < 0).sum())
                    e["local_quiet_after_s"] = int((codes[e["protected_stop"]:near_stop] < 0).sum())
            for i, event in enumerate(ordered):
                item = dict(site=site, recording=run, **event)
                for delta, key in ((-1, "previous"), (1, "next")):
                    if 0 <= i + delta < len(ordered):
                        near = ordered[i + delta]
                        a, b = (near, event) if delta < 0 else (event, near)
                        gap = b["protected_start"] - a["protected_stop"]
                        overlap = max(0, HISTORY + EDGE - gap)
                        item.update({f"{key}_event": near["id"], f"{key}_gap_s": gap,
                                     f"{key}_protection_overlap_s": overlap,
                                     f"{key}_same_group": event["group_id"] == near["group_id"]})
                event_rows.append(item)
            if run == "test":
                mixed = time, target, codes, sustained, groups
            else:
                assert not sustained.any() and np.all(target == 0)
                reference = read(ROOT / "HOW-S01/results" /
                                 ("01-local-A_reference.json" if site.startswith("01") else "02_reference.json"))
                assert digest(ROOT / reference["source"]) == reference["sha256"]
                if site.startswith("01"):
                    normal_roles = reference["pure_normal_roles"]
                else:
                    normal_roles = {key: [reference[key]["start_row"] - 29, reference[key]["end_row"]]
                                    for key in ("fit", "bank")}
                    normal_roles.update(calibration=reference["calibration_rows"],
                                        confirmation=reference["confirmation_rows"])
                normal_owner = np.full(len(time), -1, dtype=np.int8)
                for i, (role, (start, end)) in enumerate(normal_roles.items()):
                    assert (normal_owner[start:end + 1] == -1).all()
                    normal_owner[start:end + 1] = i
                    arrays["normal_" + role] = np.arange(start, end + 1)
                arrays.update(normal_time=time, normal_owner=normal_owner, normal_event=codes)
                sources[run].update(parameter_asset=reference["source"],
                                    parameter_sha256=reference["sha256"], normal_roles=normal_roles)
        time, target, codes, sustained, groups = mixed
        matrix = allocation_matrix(groups, target)
        old_folds(site, time, target, codes, sustained, groups, frozen, compare)
        candidates = {}
        for k in CFG["outer_candidates"]:
            assignment = distribute(matrix, np.arange(len(groups)), k, CFG["seed"] + k, CFG["outer_restarts"])
            if inspect_folds(site, "outer_candidate", "", k, assignment, groups, target, sustained, codes, compare):
                candidates[k] = assignment
        assert candidates
        preferred = CFG["outer_min_sustained_groups_preference"]
        choices = [k for k in candidates if min(
            row["sustained_groups"] for row in compare if row["site"] == site and row["stage"] == "outer_candidate"
            and row["candidate_k"] == k and row["role"] == "holdout") >= preferred]
        k = max(choices or candidates)
        selection = candidates[k]
        arrays.update(time=time, label=target, event=codes, sustained=sustained, outer_group_fold=selection + 1,
                      outer_row_fold=expand(groups, selection + 1, len(time)),
                      group_spans=np.array([[g.start, g.stop] for g in groups]))
        for i, group in enumerate(groups):
            for e in group.events:
                group_rows.append(dict(site=site, group_id=e["group_id"], event_id=e["id"],
                                       class_name=e["class_name"], sustained_s=e["sustained_s"],
                                       group_start_row=group.start, group_stop_row_exclusive=group.stop,
                                       protected_left=group.left, protected_right_exclusive=group.right,
                                       **{f"k{n}_fold": int(v[i]) + 1 for n, v in candidates.items()},
                                       recommended_fold=int(selection[i]) + 1))
        inner_counts = []
        for outer in range(1, k + 1):
            group_roles = roles_for(selection, outer - 1)
            add_design(arrays, manifest, site, outer, 0, "outer", group_roles, groups, target, sustained, codes)
            fit = np.flatnonzero(group_roles == 0)
            inner_options = {}
            for j in CFG["inner_candidates"]:
                assignment = distribute(matrix, fit, j, CFG["seed"] + 11 * outer + j, CFG["inner_restarts"])
                if inspect_folds(site, "inner_candidate", outer, j, assignment, groups, target, sustained, codes, compare):
                    inner_options[j] = assignment
            selected_j = CFG["preferred_inner_folds"]
            if selected_j not in inner_options:
                selected_j = max(inner_options)
            inner_counts.append(selected_j)
            for inner in range(1, selected_j + 1):
                inner_roles = roles_for(inner_options[selected_j], inner - 1)
                add_design(arrays, manifest, site, outer, inner, "inner", inner_roles, groups, target, sustained, codes)
            make_scale(arrays, scale, site, outer, group_roles, groups, target, sustained, codes)
        save(out / f"{PREFIX}{site[:2]}_Indices.npz", **arrays)
        attacks = [e for g in groups for e in g.events if e["attack_s"]]
        summary[site] = dict(sources=sources, outer_k=k, inner_k=inner_counts,
                             events=len(attacks), sustained_events=sum(bool(e["sustained_s"]) for e in attacks),
                             groups=len(groups), attack_groups=int((matrix[:, 1] > 0).sum()),
                             sustained_groups=int(matrix[:, 0].sum()), sustained_s=int(sustained.sum()),
                             roster=dict(Counter(e["class_name"] for e in attacks)))
        print(site, "outer", k, "inner", inner_counts, "attacks", len(attacks), flush=True)
    for suffix, rows in (("Event_Inventory.csv", event_rows), ("Event_Group_Manifest.csv", group_rows),
                         ("Split_Candidate_Comparison.csv", compare), ("Nested_CV_Manifest.csv", manifest),
                         ("Training_Scale_Manifest.csv", scale)):
        csv_out(out / (PREFIX + suffix), rows)
    dump(out / f"{PREFIX}Source_and_Selection.json", dict(history_seconds=HISTORY,
         source_index_sha256=digest(INDEX), baseline_sha256=digest(ROOT / "HOW-S01/results/event_split_manifest.json"),
         boundary_config_sha256=digest(HERE / "boundary_config.json"), sites=summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--raw-root", type=Path, help="Sherlock v3 root containing the two original event JSONs per site")
    args = parser.parse_args()
    run(args.output, args.raw_root)
