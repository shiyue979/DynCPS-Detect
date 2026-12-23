"""Project causally received telemetry into fixed HOW-S01 representation arms."""
import argparse
import sys

import joblib
from numba import njit
import numpy as np

from splits import DATA, FOLDS, HERE, RESULT, ROOT, US, digest, dump, intervals, read, save, timeline

sys.path.insert(0, str(ROOT / "HOW-09E"))
from study_inputs import Segment, anchor, play
from transfer_study import MODEL, NORMAL, Recording, fit_risk, fit_transform, project as project_report
from transfer_core import PARAM, BoundContent, device_types, interest, rarity, rc, p2_source
from replay_performance import CachedTape, install
from report_study import perturb
from scan_probe import empirical_bank
from minimal_detector import device_registry, fit_reference, read_inputs

CFG = read(HERE / "protocol.json")
WORK = HERE / "work"
CLOCK = anchor.content
UNIT_BASE = {"WATT": 1e6, "VAR": 1e6, "VOLT_AMPERE": 1e6, "WATT_HOUR": 1e6,
             "AMPERE": 1e3, "VOLT": 1e3, "DEGREE": 180, "PERCENT": 100}


def section(fold):
    return "02" if fold.startswith("02") else fold.replace("01-", "01-local-")


def reference(fold, record):
    if fold.startswith("02"):
        pack = joblib.load(MODEL)
        return pack["contestants"]["02/T2"], pack["blocks"], pack["confirm"], MODEL
    source = RESULT / "01_local_Normal_Parameters.joblib"
    if not source.exists():
        local_reference(record, source)
    pack = joblib.load(source)
    return pack["params"], pack["blocks"], pack["confirmation"], source


def local_reference(normal, path):
    """Rebind the unchanged 01 algorithm after detecting attack exposure in the old normalizer."""
    _, cohorts = anchor.normal_split(normal)
    time, _, target, op, _, _ = timeline("01-Basic", "train")
    assert (target == 0).all()
    safe = np.flatnonzero(np.convolve((op >= 0).astype(np.int8), np.ones(361, dtype=np.int16), "same") == 0)
    desired = [int(cohorts["calibration"][0]) // 2, int(cohorts["calibration"][0]) - 29,
               int(cohorts["confirmation"][0]) - 29]
    cuts = [int(safe[np.argmin(abs(safe - target))]) for target in desired]
    blocks = np.searchsorted(cuts, np.arange(len(time)), side="right")
    for identity in set(op) - {-1}:
        assert np.unique(blocks[op == identity]).size == 1
    fit_rows, bank_rows, cal_rows, confirm = [np.flatnonzero(blocks == i) for i in range(4)]
    fit = fit_transform(normal, blocks)
    normal._report_period = fit[2]
    registry = device_registry(normal, fit)
    content_fit = fit_rows[29:]
    batch = CLOCK.receipt_batch(normal, blocks, content_fit, fit, registry)
    tree = CLOCK.Quantiles(batch, registry["sem"])
    del batch
    base = fit_reference(read_inputs(normal, blocks, content_fit, fit, ("persistence",)), registry["sem"])
    model = BoundContent(registry, tree, base)
    _, (raw, support), _ = model.project(normal, blocks, bank_rows[29:], fit)
    model.banks = {"M1": CLOCK.tails(raw, support, device_types(registry))}
    risk = fit_risk(normal, blocks, content_fit, fit, interest(normal, fit))
    proto = {"model": model, "fit": fit, "risk": risk}
    print("01 local scan bank", flush=True)
    frames = [project_report(perturb(normal, blocks, bank_rows, condition, 12097 + 12),
                             bank_rows[29:], proto, False)[0][0] for condition in NORMAL]
    scan = empirical_bank(frames)
    scored = cal_rows[29:]
    def content_score(view):
        _, (raw, support), _ = model.project(view, blocks, scored, fit)
        score = CLOCK.map_tail(raw, support, model.banks["M1"])
        return score.max(axis=1), (support > 0).any(axis=1)

    clean, available = content_score(normal)
    content_cut = anchor.cutoff(clean, int(CFG["normal_budget"] * len(scored)))
    scale = float(max(1., np.subtract(*np.quantile(clean[available], [.75, .25]))))
    remaining, tails = 0, []
    for condition in NORMAL:
        view = perturb(normal, blocks, cal_rows, condition, 12097 + 24)
        score, qualified = content_score(view)
        m1 = qualified & (score >= content_cut)
        report = project_report(view, scored, proto, False)[0][0]
        p2, q = rarity(report, scan)
        remaining += int(CFG["normal_budget"] * len(m1)) - int(m1.sum())
        tails.append(p2[~m1 & q])
    values = np.concatenate(tails)
    cutoff = sys.modules["process"].cutoff
    params = dict(proto, scan=scan, content_cut=content_cut, process_cut=cutoff(values, max(0, remaining)),
                  content_scale=scale, report_scale=1.)
    part = dict(fit=fit_rows, bank=bank_rows, calibration=cal_rows, confirmation=confirm)
    fit_roles = {k: [int(r[0]), int(r[-1])] for k, r in part.items()}
    temp = path.with_suffix(".tmp")
    joblib.dump(dict(params=params, blocks=blocks, confirmation=confirm, roles=fit_roles), temp, compress=3)
    temp.replace(path)


def cache_path(fold, case, segment):
    return WORK / f"{section(fold)}_{case}_{segment}.npz"


def unit_log(values, scale):
    return np.sign(values) * np.log1p(np.abs(values) / scale)


def physical_states(rec, rows, canonical, units, period, age_limit):
    time = rec.times[rows]
    state = np.full((len(rows), len(canonical)), np.nan, dtype=np.float32)
    epoch = np.full(state.shape, -1, dtype=np.int16)
    age = np.full(len(rows), np.nan)
    installed = np.zeros(len(rows))
    for start in range(0, len(rows), 256):
        part = slice(start, start + 256)
        t = time[part, None]
        floor = np.maximum(t - age_limit * US, time[0])
        obs, seen = rec.applied.at(canonical, t, rec.training_history().applied_search)
        session, known = rec.sessions.at(rec.coas[canonical], t)
        live = known & (session["state"] == 1)
        eligible = seen & live & (session["peer"] == obs["peer"])
        eligible &= (obs["t"] >= session["t"]) & (obs["t"] >= floor)
        state[part] = np.where(eligible, unit_log(obs["value"], units), np.nan)
        epoch[part] = np.where(live, session["epoch"], -1)
        relative = (t - obs["t"]) / US / np.where(np.isfinite(period), period, 1.)
        known_age = eligible & np.isfinite(period)
        age[part] = np.divide(np.where(known_age, relative, 0.).sum(1), known_age.sum(1),
                              out=np.full(len(t), np.nan), where=known_age.any(1))
        installed[part] = (eligible & (obs["t"] > t - US)).mean(1)
    return state, epoch, age, installed


def finite_stats(values, top=3):
    have = np.isfinite(values)
    count = have.sum(axis=1)
    usable = np.where(have, values, -np.inf)
    pick = min(top, values.shape[1])
    tail = np.partition(usable, -pick, axis=1)[:, -pick:]
    mean = np.divide(np.where(have, values, 0.).sum(axis=1), count,
                     out=np.full(len(values), np.nan), where=count > 0)
    topmean = np.divide(np.where(np.isfinite(tail), tail, 0.).sum(axis=1), np.minimum(count, pick),
                        out=np.full(len(values), np.nan), where=count > 0)
    return np.where(count > 0, tail.max(axis=1), np.nan), topmean, mean, count / values.shape[1]


def changes_for_batch(batch, nslots, canonical, fit, scales, epochs):
    row, slot = batch.row, batch.slot
    keep = batch.qualified & (epochs[row, slot] == batch.epoch)
    row, slot = row[keep], slot[keep]
    physical = canonical[slot]
    scale = fit[1][physical]
    center = fit[0][physical]
    recent = unit_log(np.sinh(batch.value[keep]) * scale + center, scales[slot])
    older = unit_log(np.sinh(batch.anchor[keep]) * scale + center, scales[slot])
    result = np.full((len(epochs), nslots), np.nan, dtype=np.float32)
    result[row, slot] = recent - older  # per-slot tape is time ordered; use the latest qualifying receipt
    return result


def signed_innovation(tree, batch):
    result = np.full(len(batch.slot), np.nan, dtype=np.float32)
    x = tree.features(batch)
    tags = tree.tags[batch.slot]
    for name, (model, distrib) in tree.models.items():
        take = batch.qualified & (tags == name)
        if take.any():
            lo, mid, hi = distrib[model.apply(x[take])].T
            delta = batch.target[take] - mid
            scale = np.maximum(np.where(delta >= 0, hi - mid, mid - lo), tree.settings["scale_floor"])
            result[take] = delta / scale
    return result


@njit(cache=True)
def temporal_tracks(count, signed, absolute, post, epoch, device, ndevice, span):
    """Within a slot and active connection generation, consume each receipt once."""
    size, nslot = count.shape
    sums = np.zeros((nslot, 4))
    generation_start = np.zeros(nslot, np.int32)
    last = np.full(nslot, -1, np.int32)
    output = np.full((size, 8), np.nan)
    for i in range(size):
        device_sum = np.zeros((ndevice, 4))
        device_age = np.full(ndevice, span + 1)
        for j in range(nslot):
            if i == 0 or epoch[i, j] != epoch[i - 1, j]:
                sums[j, :] = 0
                generation_start[j] = i
                last[j] = -1
            if epoch[i, j] < 0:
                continue
            past = i - span
            if past >= generation_start[j]:
                sums[j, 0] -= count[past, j]
                sums[j, 1] -= signed[past, j]
                sums[j, 2] -= absolute[past, j]
                sums[j, 3] -= post[past, j]
            if count[i, j]:
                last[j] = i
                sums[j, 0] += count[i, j]
                sums[j, 1] += signed[i, j]
                sums[j, 2] += absolute[i, j]
                sums[j, 3] += post[i, j]
            if sums[j, 0] > 0:
                d = device[j]
                device_sum[d, :] += sums[j, :]
                device_age[d] = min(device_age[d], i - last[j])
        support, age = 0., 0.
        n = 0
        max_post, max_abs, max_consistency, signed_lead, lead_abs = 0., 0., 0., 0., -1.
        for d in range(ndevice):
            c, sign, strength, capped = device_sum[d, :]
            if c > 0:
                n += 1
                support += c
                age += device_age[d]
                max_post = max(max_post, capped / c)
                max_abs = max(max_abs, strength / c)
                if strength > 0:
                    max_consistency = max(max_consistency, abs(sign) / strength)
                if abs(sign / c) > lead_abs:
                    signed_lead, lead_abs = sign / c, abs(sign / c)
        output[i, 1] = n / ndevice
        output[i, 3] = support / ndevice
        if n:
            output[i, 0] = max_post
            output[i, 2] = age / n
            output[i, 4] = max_abs
            output[i, 5] = max_consistency
            output[i, 6] = signed_lead
            output[i, 7] = min(i + 1, span)
    return output


def temporal(batch, signed, shared, epochs, registry):
    admitted = shared & (epochs[batch.row, batch.slot] == batch.epoch)
    ij = batch.row[admitted], batch.slot[admitted]
    count = np.zeros(epochs.shape, np.int16)
    sign, absolute, post = [np.zeros(epochs.shape, np.float32) for _ in range(3)]
    residual = signed[admitted]
    np.add.at(count, ij, 1)
    np.add.at(sign, ij, residual)
    np.add.at(absolute, ij, np.abs(residual))
    np.add.at(post, ij, np.maximum(np.abs(residual) - 1, 0))
    order, starts = registry["order"], registry["starts"]
    device = np.empty(epochs.shape[1], np.int32)
    device[order] = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(order)]))
    return [temporal_tracks(count, sign, absolute, post, epochs, device, len(starts), span)
            for span in CFG["history_windows_seconds"]]


def project(rec, blocks, rows, params, pressure=False):
    content, fit = params["model"], params["fit"]
    reg = content.registry
    lookup = {slot["key"]: i for i, slot in enumerate(rec.slots)}
    canonical = np.array([lookup[k] for k in reg["slot_names"]])
    units = np.array([s.split("|")[-2] for s in reg["sem"]])
    scales = np.array([UNIT_BASE.get(unit, 1.) for unit in units])
    time = rec.times[rows]
    assert np.all(np.diff(time) == US)
    label_free = physical_states(rec, rows, canonical, scales, fit[2][canonical], CLOCK.HISTORY - 1)
    state, epochs, relative_age, installed = label_free
    batch = CLOCK.receipt_batch(rec, blocks, rows, fit, reg)
    signed = signed_innovation(content.tree, batch)
    shared = np.isfinite(signed) & np.isfinite(CLOCK.persistence(batch, content.reference))
    raw, support, *_ = CLOCK.aggregate(batch, np.abs(signed), reg, shared)
    bank = content.banks["M1"]
    has_bank = np.zeros(len(reg["names"]), dtype=bool)
    has_bank[[i for i, *_ in bank]] = True
    local_m1 = np.where((support > 0) & has_bank, CLOCK.map_tail(raw, support, bank), np.nan)
    m_max, m_top, m_mean, m_share = finite_stats(local_m1)
    m_q = np.isfinite(m_max)
    m_hi = np.divide((local_m1 >= -np.log(.05)).sum(1), np.isfinite(local_m1).sum(1),
                     out=np.full(len(rows), np.nan), where=m_q)

    print("  report replay", len(rows), flush=True)
    tape = CachedTape(rec, rows, fit, *interest(rec, fit))
    np.testing.assert_array_equal(tape.period_class, params["risk"].classes)
    bg = tape.background("G0")
    local_p2, p_share = p2_source(tape, bg, params["risk"])
    p_raw, winner = rc.system(local_p2)
    valid_winner = winner >= 0
    ii = np.arange(len(time))
    bg_rate = bg.rate[ii, np.maximum(winner, 0)]
    bg_jitter = bg.jitter[ii, np.maximum(winner, 0)]
    report_cfg = sys.modules["process"].CFG
    g = np.searchsorted(report_cfg["miss_bands"], bg_rate, side="right")
    j = np.searchsorted(report_cfg["irregular_bands"], bg_jitter, side="right")
    scan, p_q = rarity((p_raw, valid_winner, g * (len(report_cfg["irregular_bands"]) + 1) + j), params["scan"])
    p_system = np.where(p_q, scan, np.nan)
    _, p_top, p_mean, _ = finite_stats(local_p2)
    complete = tape.p0.qualification["completed"].mean(1)
    missed = np.where(valid_winner, rc.system(tape.p0.absolute)[0], np.nan)
    del tape, local_p2

    ref = np.fmax((m_max - np.nextafter(params["content_cut"], -np.inf)) / params["content_scale"],
                  (p_system - params["process_cut"]) / params["report_scale"])
    native = (m_q & (m_max >= params["content_cut"])) | (p_q & (p_system > params["process_cut"]))
    np.testing.assert_array_equal(ref > 0, native)
    m = np.column_stack((m_max, m_top, m_mean, m_hi))
    p = np.column_stack((p_system, p_raw * np.where(valid_winner, 1., np.nan), p_top, p_mean, missed,
                         np.where(valid_winner, bg_rate, np.nan), np.where(valid_winner, bg_jitter, np.nan)))
    availability = np.column_stack((installed, m_share, support.mean(1), relative_age, p_share, complete, ~m_q, ~p_q))
    simple_support = m_q | valid_winner
    out = {"time": time, "Ref": ref, "Ref_native": native,
           "S0": state, "S0_q": np.isfinite(state).any(1),
           "S2_no_availability": np.column_stack((m, p)), "S2_no_availability_q": simple_support,
           "S2": np.column_stack((m, p, availability)), "S2_q": simple_support}
    if not pressure:
        out.update(S2_M1=m, S2_M1_q=m_q, S2_P2=p, S2_P2_q=valid_winner)
        delta = changes_for_batch(batch, len(canonical), canonical, fit, scales, epochs)
        out["S1a_q"] = out["S1b_q"] = np.isfinite(delta).any(1)
        out["S1a"] = np.column_stack((delta, np.abs(delta)))
        order, starts = reg["order"], reg["starts"]
        amplitude = np.where(np.isfinite(delta), np.abs(delta), -np.inf)
        devices = np.maximum.reduceat(amplitude[:, order], starts, axis=1)
        devices[~np.isfinite(devices)] = np.nan
        dmax, dtop, dmean, dcover = finite_stats(devices)
        pos, neg = np.maximum(delta, 0), np.maximum(-delta, 0)
        s1b = [dmax, dtop, dmean, dcover, finite_stats(pos)[1], finite_stats(neg)[1]]
        for unit in np.unique(units):
            if unit == "NONE":
                continue
            s1b.extend(finite_stats(np.abs(delta[:, units == unit]))[1:])
        out["S1b"] = np.column_stack(s1b)
    print("  time history", len(rows), flush=True)
    tracks = temporal(batch, signed, shared, epochs, reg)
    out["S3"] = np.column_stack([out["S2"], *tracks])
    out["S3_q"] = simple_support | np.isfinite(tracks[-1][:, 0])
    if not pressure:
        out["S3_post"] = np.column_stack([out["S2"], *(x[:, :4] for x in tracks)])
        out["S3_post_q"] = out["S3_q"]
    return {k: v.astype(np.float32) if v.ndim == 2 else v for k, v in out.items()}


def register_reference(fold, normal, params, blocks, confirmation, source):
    if fold.startswith("02"):
        lock = read(source.with_name("02_Pre_Evaluation_Lock.json"))
        key = source.relative_to(ROOT).as_posix()
        expected = next(v for p, v in lock["hashes"].items() if p.replace("\\", "/") == key)
        assert digest(source) == expected
        cal = np.flatnonzero(blocks == 3)
        confirm = confirmation
        details = {**lock["split"], "supervised_rows_in_reference": 0,
                   "normal_fit_perturbations": lock["cases"]}
    else:
        roles = joblib.load(source)["roles"]
        cal = np.flatnonzero(blocks == 2)
        confirm = confirmation
        old = PARAM / f"01_{fold[-1]}.joblib"
        details = {"pure_normal_roles": roles,
                   "archived_parameter_source": old.relative_to(ROOT).as_posix(),
                   "archived_parameter_sha256": digest(old),
                   "archived_normalizer": "Frozen v1 mixed training partition, containing attack rows. Preserved as historical reference.",
                   "supervised_rows_in_reference": 0, "normal_fit_perturbations": NORMAL}
    assert np.all(normal.labels[np.r_[cal, confirm]] == 0)
    details.update(source=source.relative_to(ROOT).as_posix(), sha256=digest(source),
                   native_cuts={k: params[k] for k in ("content_cut", "process_cut", "content_scale", "report_scale")},
                   calibration_rows=[int(cal[0]), int(cal[-1])],
                   confirmation_rows=[int(confirm[0]), int(confirm[-1])])
    if not (RESULT / f"{section(fold)}_reference.json").exists():
        dump(RESULT / f"{section(fold)}_reference.json", details)
    return cal, confirm


def run(fold, case):
    install()
    WORK.mkdir(exist_ok=True)
    scene = FOLDS[fold]
    clean = case == "clean"
    # Both 02 directions use identical chronological partitions and receipt features.
    canonical_fold = "02-A" if fold.startswith("02") else fold
    with np.load(RESULT / f"{canonical_fold}_split.npz") as split:
        owner = split["owner"]
    normal = Recording(DATA / scene / "train")
    params, normal_blocks, confirmation, source = reference(fold, normal)
    normal._report_period = params["fit"][2]
    cal, confirm = register_reference(fold, normal, params, normal_blocks, confirmation, source)
    normal_roles = {"calibration": cal, "confirmation": confirm} if clean else {"confirmation": confirm}
    for name, rows in normal_roles.items():
        path = cache_path(fold, case, name)
        if not path.exists():
            # Retain in-role warm-up when the archived sample range starts later.
            rows = np.arange(rows[0], rows[-1] + 1)
            block = normal_blocks.copy()
            block[:rows[0]] = -211
            block[rows[-1] + 1:] = -212
            view = play(Segment(name, normal, block, rows), case)
            print(fold, case, name, len(rows), flush=True)
            save(path, row=rows, **project(view, block, rows, params, pressure=not clean))
            del view
    del normal
    tasks = []
    for role in range(3):
        if not clean and role == 1:
            continue
        for i, rows in enumerate(intervals(owner, role)):
            if not clean and not fold.startswith("02") and role != 2:
                continue
            name = f"mixed_{role}_{i}"
            if not cache_path(fold, case, name).exists():
                tasks.append((name, rows))
    if not tasks:
        return
    rec = Recording(DATA / scene / "test")
    rec._report_period = params["fit"][2]
    for name, rows in tasks:
        print(fold, case, name, len(rows), flush=True)
        view = play(Segment(name, rec, owner, rows), case)
        save(cache_path(fold, case, name), row=rows, **project(view, owner, rows, params, pressure=not clean))
        del view


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", choices=tuple(FOLDS))
    parser.add_argument("--case", default="clean")
    args = parser.parse_args()
    run(args.fold, args.case)
