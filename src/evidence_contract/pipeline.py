"""Sparse receipt index, causal windows, split-only transforms and packed batches."""
import bisect
import csv
import json
from pathlib import Path

import numpy as np

from reconstruct import FROZEN, PROJECT, US, WORKSPACE, hash_file, load

STATES = ("received", "held", "snapshot_value", "no_observation",
          "not_applicable", "unconfirmed_semantics", "schema_only")
PARTS = ("train", "validation", "test")


def numeric_label(value):
    return int(value is not False and "benign event" not in str(value).lower())


def changes(times):
    return np.r_[True, times[1:] != times[:-1]]


def optional(value):
    valid = np.isfinite(value)
    return np.where(valid, np.log1p(np.maximum(value, 0)), 0), valid.astype(np.float32)


class CoarseSearch:
    """Locate the relevant range with sparse block maxima, then search it exactly."""
    def __init__(self, keys, block=256):
        self.keys, self.block = keys, block
        self.maxima = keys[block-1::block].copy() if len(keys)>=block else np.empty(0,dtype=keys.dtype)

    @property
    def nbytes(self):
        return self.maxima.nbytes

    def searchsorted(self, query, side="left"):
        if not self.maxima.size:
            return self.keys.searchsorted(query,side=side)
        lo = self.maxima.searchsorted(query,side=side)*self.block
        hi = np.minimum(lo+self.block,len(self.keys))
        for _ in range(self.block.bit_length()):
            active = lo < hi
            mid = (lo+hi)//2
            value = self.keys[np.minimum(mid,len(self.keys)-1)]
            lower = value < query if side == "left" else value <= query
            lo = np.where(active & lower,mid+1,lo)
            hi = np.where(active & ~lower,mid,hi)
        return lo


class Lookup:
    """Search a compact sorted (key, capture time) index without per-slot loops."""
    def __init__(self, rows, ids, start, span, *, sorted_rows=False):
        keys = ids.astype(np.int64) * span + rows["t"] - start
        if not sorted_rows:
            order = np.argsort(keys, kind="stable")
            rows, keys = rows[order], keys[order]
        self.rows, self.keys = rows, keys
        self.start, self.span = start, span

    def at(self, index, times, search=None):
        target = np.asarray(index, dtype=np.int64) * self.span + np.asarray(times, dtype=np.int64) - self.start
        if not len(self.rows):
            return np.zeros(target.shape, dtype=self.rows.dtype), np.zeros(target.shape, dtype=bool)
        source = self.keys if search is None else search
        slot = source.searchsorted(target, side="right") - 1
        safe = np.maximum(slot, 0)
        good = (slot >= 0) & (self.keys[safe] // self.span == np.asarray(index))
        return self.rows[safe], good


EVENT = np.dtype([("t", "<i8"), ("state", "i1"), ("epoch", "<i4"), ("peer", "<u4")])


class TrainingHistory:
    """Sparse receipt ticks and session starts sufficient for the two history features."""
    def __init__(self, recording):
        ticks = len(recording.times)
        dtype = np.int32 if recording.n*ticks <= np.iinfo(np.int32).max else np.int64
        self.offsets = recording.ids.astype(dtype)*ticks
        # Valid receipts are already sorted by slot and receive time. Collapse
        # multiple receipts in one tick, independent of their numeric values.
        keys = recording.valid["slot"].astype(dtype)*ticks
        at = recording.times.searchsorted(recording.valid["t"])
        inside = at < ticks
        keys += at.astype(dtype)
        keys = keys[inside]
        self.receipt_ticks = keys[changes(keys)] if keys.size else keys
        self.receipt_search = self.search(self.receipt_ticks)
        self.applied_search = self.search(recording.applied.keys)
        self.raw_search = self.search(recording.raw.keys)

        sessions = recording.sessions
        coas = sessions.keys // sessions.span
        first = (changes(coas) | changes(sessions.rows["epoch"])) if coas.size else np.zeros(0,dtype=bool)
        self.epoch_starts = Lookup(sessions.rows[first][["t"]], coas[first], recording.start,
                                   recording.span, sorted_rows=True)

    @property
    def nbytes(self):
        arrays = (self.offsets,self.receipt_ticks,self.epoch_starts.rows,self.epoch_starts.keys)
        searches = (self.receipt_search,self.applied_search,self.raw_search)
        return sum(x.nbytes for x in arrays) + sum(x.nbytes for x in searches if x is not None)

    @staticmethod
    def search(keys):
        # Medium and small indices already fit the native search's working set.
        return CoarseSearch(keys) if len(keys) >= 2_000_000 else None

    def at(self, rec, target, start, lower, latest):
        epoch, known = self.epoch_starts.at(rec.coas, rec.times[target])
        first = np.maximum(lower, rec.times.searchsorted(epoch["t"]))
        alive = np.where(known, target-first+1, 0)

        # The cut's first tick admits only receives at or after its decision
        # time. Later ticks can count any receipt in their corresponding bin.
        safe = np.maximum(first,start+1).astype(self.offsets.dtype)
        bins = self.receipt_ticks if self.receipt_search is None else self.receipt_search
        before = bins.searchsorted(self.offsets+safe)
        through = bins.searchsorted(self.offsets+target,side="right")
        updates = np.maximum(through-before,0)
        if start > 0 and (first == start).any():
            if target == start:
                obs, found = latest["obs"][0], latest["has"][0]
            else:
                obs, found = rec.applied.at(rec.ids, rec.times[start], self.applied_search)
            updates += (first == start) & found & (obs["t"] == rec.times[start])
        return np.where(known,updates,0),alive


class Recording:
    def __init__(self, root):
        self.root = Path(root)
        self.meta = load(self.root / "recording.json")
        self.slots = load(self.root / "channel_registry.json")
        self.relations = load(self.root / "relation_registry.json")
        self.times = np.load(self.root / "decisions_us.npy")
        self.labels = np.array([numeric_label(x) for x in load(self.root / "labels_sidecar.json")], np.float32)
        self.coas = np.array([r["coas"][0] if len(r["coas"]) == 1 else 0 for r in self.slots], dtype=np.int64)
        self.types = [r["semantic"] for r in self.slots]
        self.event_roles = np.array(["|is_closed|" in key and "|MEASUREMENT|" in key for key in self.types])
        self.device = np.unique([r["device"] for r in self.slots], return_inverse=True)[1]
        self.n = len(self.slots)
        self.ids = np.arange(self.n)
        self.start = min(self.times[0], self.meta["capture_start_us"]) - 100 * US
        self.span = max(self.times[-1], self.meta["capture_end_us"]) - self.start + 100 * US
        packs = []
        for item in self.meta["chunks"]:
            with np.load(self.root / item["name"]) as block:
                packs.append(block["events"])
        wire = np.concatenate(packs)
        del packs
        valid = wire[(wire["flag"] & 3) == 1]
        # Equal-time conflicted values or sources have no unambiguous installation.
        order = np.lexsort((valid["t"], valid["slot"]))
        v = valid[order]
        new = np.r_[True, (v["slot"][1:] != v["slot"][:-1]) | (v["t"][1:] != v["t"][:-1])]
        heads = np.flatnonzero(new)
        good = ((np.minimum.reduceat(v["value"], heads) == np.maximum.reduceat(v["value"], heads))
                & (np.minimum.reduceat(v["peer"], heads) == np.maximum.reduceat(v["peer"], heads)))
        self.conflicts = int((~good).sum())
        self.valid = v[heads[good]]
        del v, valid
        data = wire[(wire["flag"] & 3) != 2]
        self.raw = Lookup(data, data["slot"], self.start, self.span)
        del data
        commands = wire[(wire["flag"] & 3) == 2]
        self.commands = Lookup(commands, commands["slot"], self.start, self.span)
        self.applied = Lookup(self.valid, self.valid["slot"], self.start, self.span, sorted_rows=True)
        del wire
        epoch, last, seq, ids, peers = {}, {}, [], [], {}
        for t, coa, peer, status in load(self.root / "sessions.json"):
            state = 1 if status == "connected" else 0
            # The opportunity registry is fixed at startup. Later sessions can
            # change admission, but cannot retroactively define source groups.
            if state == 1 and t <= self.times[0]:
                peers.setdefault(coa,set()).add(peer)
            if last.get(coa) == (state, peer):
                continue
            epoch[coa] = epoch.get(coa, 0) + state
            last[coa] = (state, peer)
            ids.append(coa)
            seq.append((t, state, epoch[coa], peer))
        self.sessions = Lookup(np.asarray(seq, dtype=EVENT), np.asarray(ids), self.start, self.span)
        self.confirmed_group_coas = np.array([c if len(peers.get(c,()))==1 else 0 for c in self.coas])
        self.reconnects = sum(max(0, x-1) for x in epoch.values())
        address_to_slot = {addr: r["index"] for r in self.slots for addr in r["addresses"]}
        self.rel_indices = np.asarray([[address_to_slot[e["address"]] for e in x["inputs"]]
                                      + [address_to_slot[x["readback"]], address_to_slot[x["command"]]]
                                      for x in self.relations], dtype=np.int64)
        self._training_history = None

    def training_history(self):
        if self._training_history is None:
            self._training_history = TrainingHistory(self)
        return self._training_history

    def channels(self, rows, floor, *, history=None):
        time = self.times[np.asarray(rows)][:, None]
        previous = np.r_[self.times[np.maximum(np.asarray(rows)-1, 0)]][:, None]
        obs, has = self.applied.at(self.ids, time, history.applied_search if history is not None else None)
        raw, heard = self.raw.at(self.ids, time, history.raw_search if history is not None else None)
        conn, session_known = self.sessions.at(self.coas, time)
        has &= obs["t"] >= floor
        heard &= raw["t"] >= floor
        peer_matches = obs["peer"] == conn["peer"]
        live = (session_known & (conn["state"] == 1) & peer_matches & (obs["t"] >= conn["t"]))
        eligible = has & live
        update = has & ((obs["t"] > previous) | (previous < floor))
        age = np.where(has, (time - obs["t"]) / US, np.nan)
        silence = np.where(heard, (time - raw["t"]) / US, np.nan)
        return dict(obs=obs, raw=raw, has=has, heard=heard, eligible=eligible, current_known=session_known,
                    conn=conn, update=update, age=age, silence=silence, time=time,
                    state=np.where(has, np.where(update, 0, 1), 3), source_age=np.full(age.shape, np.nan))

    def relation(self, channels, floor, tolerance=1., policy="both", period=None, age_limit=3.):
        a, b, sw, command = self.rel_indices.T
        obs, conn = channels["obs"], channels["conn"]
        time, has, eligible = channels["time"], channels["has"], channels["eligible"]
        cmd, cmd_known = self.commands.at(command, time)
        cmd_valid = cmd_known & (cmd["t"] >= floor) & (cmd["peer"] == conn["peer"][:, command])
        reported = eligible[:, sw] & (~cmd_valid | (obs["t"][:, sw] > cmd["t"]))
        prior_value = np.array([r["initial"] if r["initial"] is not None else -1 for r in self.relations], dtype=np.int8)
        epoch = conn["epoch"][:, sw]
        # Prior never reactivates after an in-record report/execute. A split reset
        # does not grant engineering state in the middle of a recording.
        prior_known = (~has[:, sw] & ~cmd_valid & (epoch == 1) & (conn["state"][:, sw] == 1)
                       & channels["current_known"][:, sw] & (floor <= self.times[0]) & (prior_value >= 0))
        use_prior = prior_known & (policy != "readback")
        use_report = reported & (policy != "engineering")
        wiring = np.where(use_report, (obs["value"][:, sw] == 1).astype(np.int8),
                          np.where(use_prior, prior_value, -1)).astype(np.int8)
        cut = np.where(use_report, obs["t"][:, sw], conn["t"][:, sw])
        after = np.where(use_report, (obs["t"][:, a] > cut) & (obs["t"][:, b] > cut),
                         (obs["t"][:, a] >= cut) & (obs["t"][:, b] >= cut))
        eligible_pair = eligible[:, a] & eligible[:, b]
        seen = has[:, a] & has[:, b]
        known_sessions = channels["current_known"][:, a] & channels["current_known"][:, b]
        inputs = np.where(seen & ~known_sessions, -1, eligible_pair.astype(np.int8))
        inputs = np.where((inputs == 1) & (wiring == 1) & ~after, 0, inputs)
        skew = np.where(seen, np.abs(obs["t"][:, a] - obs["t"][:, b])/US, np.nan)
        timing = np.where(seen, (skew <= tolerance).astype(np.int8), -1)
        if period is not None and age_limit is not None:
            usable = (channels["age"][:, a] <= age_limit * period[a]) & (channels["age"][:, b] <= age_limit * period[b])
            known = np.isfinite(period[a]) & np.isfinite(period[b])
            timing = np.where((timing != 0) & ~known, -1, np.where((timing == 1) & ~usable, 0, timing))
        values = np.stack(np.broadcast_arrays(wiring, inputs, timing), axis=-1)
        qualified = np.where((values == 0).any(-1), 0, np.where((values == 1).all(-1), 1, -1))
        residual = np.where(qualified == 1, obs["value"][:, a] - obs["value"][:, b], np.nan)
        return dict(qualified=qualified, wiring=wiring, inputs=inputs, timing=timing, residual=residual, skew=skew,
                    prior=prior_known, readback=reported, source=np.where(use_report, 2, np.where(use_prior, 1, 0)),
                    prior_position=np.broadcast_to(prior_value, wiring.shape),
                    readback_position=np.where(has[:, sw], obs["value"][:, sw], np.nan),
                    readback_us=np.where(has[:, sw], obs["t"][:, sw], -1),
                    command_us=np.where(cmd_valid, cmd["t"], -1), epoch=epoch)


def partitions(recording, fold="A"):
    if recording.meta["scene"] == "01-Basic" and recording.meta["run"] == "test":
        m = load(FROZEN / "HOW-02_Frozen_Manifest.json")["acceptance"]["historical_protocol"]
        path = next(Path(x) for x in m["files"] if Path(x).parent.name == fold)
        assert hash_file(path) == m["files"][str(path)]
        meta_path = next(Path(x) for x in m["files"] if x.endswith("metadata.npz"))
        assert hash_file(meta_path) == m["files"][str(meta_path)]
        with np.load(meta_path) as ref:
            assert np.array_equal(np.rint(ref["timestamps"] * US).astype(np.int64), recording.times)
        with np.load(path) as p:
            out = {name: p[name] for name in PARTS}
            return p["partition"], out, "HOW-02 frozen 01 two-fold event protocol"
    n = len(recording.times)
    t = recording.times
    if recording.meta["run"] == "train" and recording.meta["scene"] == "02-Semiurban":
        frozen = load(FROZEN / "HOW-02_Frozen_Manifest.json")
        path = Path(next(iter(frozen["acceptance"]["historical_protocol"]["files"]))).parents[1]
        ranges = load(path / "semiurban_confirmation_v1/threshold_lock.json")
        blocks = np.full(n,-1,dtype=np.int64)
        for i,name in enumerate(("calibration_range","normal_check_range")):
            lo,hi = ranges[name]
            blocks[(t/US >= lo) & (t/US <= hi)] = i
        policy = "archived 02 normal calibration/normal-check intervals with the recorded gap"
    elif recording.meta["run"] == "train":
        blocks = np.where(np.arange(n) < int(n*.7), 0, 1)
        policy = "normal recording chronological 70/30 development/validation carve-out"
    else:
        # Protected union includes declared benign operations and recovery.
        protected = []
        path = WORKSPACE / "EXP00_Sherlock_Audit_2026-11-29/event_isolation_index.csv"
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["dataset"] == recording.meta["scene"] and row["split"] == "test":
                    protected.append((float(row["start"]), float(row["recovery"] or row["end"])))
        assert protected
        safe = np.ones(n, dtype=bool)
        for left, right in protected:
            safe &= ~((t/US >= left-30) & (t/US <= right+30))
        candidates = np.flatnonzero(safe)
        cuts = [int(candidates[np.argmin(abs(candidates - n*f))]) for f in (.5, .75)]
        assert cuts[0] < cuts[1]
        blocks = np.searchsorted(cuts, np.arange(n), side="right")
        policy = "02 chronological 50/25/25 targets moved to event/recovery-free gaps with 30s margins"
    starts = np.maximum.accumulate(np.where(changes(blocks), np.arange(n), 0))
    return blocks, {name: np.flatnonzero((blocks == i) & (np.arange(n)-starts >= 29))
                    for i,name in enumerate(PARTS)}, policy


def fit_transform(recording, blocks):
    v = recording.valid
    row = np.searchsorted(recording.times, v["t"])
    safe = np.minimum(row, len(blocks)-1)
    first = np.r_[True, blocks[1:] != blocks[:-1]]
    selected = (v["t"] >= recording.times[0]) & (row < len(blocks)) & (blocks[safe] == 0)
    # Receipts preceding the first decision of a later train interval belong to its preceding partition.
    selected &= (~first[safe] | (v["t"] == recording.times[safe]))
    return fit_selected(recording, v[selected], row[selected], first)


def fit_selected(recording, v, row, boundaries):
    seg = np.cumsum(boundaries)
    types = sorted(set(recording.types))
    loc = np.zeros(recording.n)
    scale = np.ones(recording.n)
    period = np.full(recording.n, np.nan)
    yy = v["value"]
    spans = np.searchsorted(v["slot"], np.arange(recording.n + 1))
    # Statistics stay within measurement semantic/unit/terminal and permitted intervals.
    for key in types:
        ids = [i for i, k in enumerate(recording.types) if k == key]
        samples = np.concatenate([yy[spans[i]:spans[i+1]:max(1,(spans[i+1]-spans[i])//300)] for i in ids])
        if samples.size:
            m, a, b = np.quantile(samples, [.5,.25,.75])
            loc[ids], scale[ids] = m, max(float(b-a), abs(m)*1e-6, 1e-6)
        else:
            # Registered magnitudes are already in indicated units. This is an
            # engineering numeric fallback for genuinely unfit semantic groups.
            scale[ids] = {"WATT": 1e6, "VAR": 1e6, "WATT_HOUR": 1e6, "AMPERE": 1e3,
                          "DEGREE": 180., "PERCENT": 100.}.get(key.split("|")[-2],1.)
    for i in range(recording.n):
        sl = slice(spans[i], spans[i+1])
        periodic = (v["flag"][sl] & 4) > 0
        if periodic.sum() < 21:
            continue
        times = v["t"][sl][periodic]
        pts = row[sl][periodic]
        coa = recording.coas[i]
        ses, known = recording.sessions.at(coa, times)
        origin = v["peer"][sl][periodic]
        matching = origin == ses["peer"]
        same = ((ses["epoch"][1:] == ses["epoch"][:-1]) & (seg[pts[1:]] == seg[pts[:-1]])
                & matching[1:] & matching[:-1]
                & known[1:] & known[:-1] & (ses["state"][1:] == 1) & (ses["state"][:-1] == 1))
        gaps = np.diff(times)[same] / US
        if len(gaps) >= 20:
            m = np.median(gaps)
            if m > 0 and np.quantile(gaps,.9) <= 2*m:
                period[i] = m
    return loc, scale, period


def group_index(coas, strategy):
    keys = [int(c) if c else (-(i+1) if strategy == "separate" else 0) for i,c in enumerate(coas)]
    return np.unique(keys, return_inverse=True)[1].astype(np.int64)


def vocab():
    with (FROZEN/"measurement_semantic_dictionary.csv").open(encoding="utf-8-sig", newline="") as f:
        types = sorted({row["semantic_id"] for row in csv.DictReader(f)})
    with (FROZEN/"relation_registry.csv").open(encoding="utf-8-sig", newline="") as f:
        relation = sorted({row["family"] for row in csv.DictReader(f) if "terminal_voltage" in row["family"]})
    return {k:i+1 for i,k in enumerate(types)}, {k:i+1 for i,k in enumerate(relation)}


class EvidenceDataset:
    """PyTorch map-style dataset backed by a reusable recording and fit."""
    def __init__(self, recording, blocks, targets, transform, config, include_relations=True, *, backend="indexed"):
        if backend not in {"indexed", "reference"}:
            raise ValueError(f"Unknown data backend: {backend}")
        self.rec, self.blocks, self.targets, self.transform, self.cfg = recording, blocks, targets, transform, config
        self.history = recording.training_history() if backend == "indexed" else None
        self.include_relations = include_relations
        self.starts = np.maximum.accumulate(np.where(changes(blocks), np.arange(len(blocks)), 0))
        c, r = vocab()
        self.types = np.array([c.get(s,0) for s in recording.types], np.int64)
        self.rtypes = np.array([r.get(s["family"],0) for s in recording.relations], np.int64)
        self.groups = group_index(recording.confirmed_group_coas, config["unknown_source"])
        paths = [tuple(sorted(set(recording.confirmed_group_coas[p[:2]]))) if all(recording.confirmed_group_coas[p[:2]])
                 else (-(i+1),) if config["unknown_source"]=="separate" else (0,)
                 for i,p in enumerate(recording.rel_indices)]
        rel_group = {k:i for i,k in enumerate(sorted(set(paths)))}
        self.rgroups = np.array([rel_group[k] for k in paths], np.int64)
        period = transform[2]
        self.period_features = optional(period)
        self.event_modes = np.where(np.isfinite(period),1,np.where(recording.event_roles,2,0)).astype(np.int64)
        known_budget = config.get("known_group_budget",1.)
        unknown_budget = config.get("unknown_group_budget",1.)
        confirmed = recording.confirmed_group_coas>0
        self.channel_budget = np.where(confirmed,known_budget,unknown_budget).astype(np.float32)
        self.relation_budget = np.where(np.all(confirmed[recording.rel_indices[:,:2]],axis=1),
                                        known_budget,unknown_budget).astype(np.float32)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, i):
        target = int(self.targets[i])
        rec = self.rec
        start = int(self.starts[target])
        lower = max(start, target-29)
        floor = int(rec.times[start])
        if self.history is not None:
            c = rec.channels([target],floor,history=self.history)
            updates, alive = self.history.at(rec,target,start,lower,c)
        else:
            c = rec.channels(np.arange(lower,target+1),floor)
            same_epoch = (c["conn"]["epoch"] == c["conn"]["epoch"][-1]) & c["current_known"]
            alive = same_epoch.sum(0)
            updates = (c["update"] & same_epoch).sum(0)
        loc, scale, period = self.transform
        obs = c["obs"][-1]
        last = lambda key: c[key][-1]
        age, rel = last("age"), last("age") / period
        updates = updates / np.maximum(1, alive)
        quality = np.where(last("has") & (obs["q"] >= 0), (obs["q"] == 0).astype(np.float32), np.nan)
        wq = last("raw")["q"]
        features = np.column_stack([np.eye(7, dtype=np.float32)[last("state")],
                                    last("has"), last("heard"), last("eligible"), last("update"),
                                    last("current_known"), last("conn")["state"], last("conn")["epoch"] > 1,
                                    *optional(age), *optional(last("silence")), *optional(rel), *self.period_features,
                                    last("heard") & (wq >= 0), last("heard") & (wq == 0),
                                    updates, alive/(target-lower+1),
                                    np.zeros(rec.n)]) # true source age known bit
        data = dict(x=np.arcsinh((np.where(last("eligible"), obs["value"], loc)-loc)/scale).astype(np.float32),
                    process=features.astype(np.float32), eligible=last("eligible"), age=age.astype(np.float32),
                    relative=rel.astype(np.float32), quality=quality.astype(np.float32),
                    mode=self.event_modes,
                    group=self.groups, device=rec.device, typ=self.types,
                    opportunity_budget=self.channel_budget)
        relations = {}
        if self.include_relations:
            latest = {key: val[-1:] for key,val in c.items()}
            rr = rec.relation(latest, floor, self.cfg["relation_tolerance_s"], self.cfg["relation_source"],
                              period, self.cfg["relation_age_limit_periods"])
            z = {key: a[0] for key,a in rr.items()}
            proc = np.column_stack([np.eye(3, dtype=np.float32)[z[k]+1]
                                    for k in ("qualified","wiring","inputs","timing")] +
                                   [np.eye(3, dtype=np.float32)[z["source"]], z["prior"], z["readback"],
                                    *optional(z["skew"]), z["epoch"] > 1])
            relations = dict(x=np.arcsinh(np.nan_to_num(z["residual"]) / self.cfg["residual_scale_pu"]).astype(np.float32),
                             process=proc.astype(np.float32), eligible=z["qualified"] == 1, skew=z["skew"].astype(np.float32),
                             source=z["source"].astype(np.int64), group=self.rgroups, typ=self.rtypes,
                             endpoints=rec.rel_indices[:,:2],
                             opportunity_budget=self.relation_budget)
        return dict(channels=data, relations=relations, label=rec.labels[target], row=target,
                    time_us=int(rec.times[target]), window_start=lower)


def collate(samples):
    import torch

    out = {}
    channels_offset = np.cumsum([0]+[len(s["channels"]["x"]) for s in samples[:-1]])
    for name in ("channels","relations"):
        parts = [s[name] for s in samples]
        if not parts[0]:
            out[name] = {}
            continue
        fields = {}
        for k in parts[0]:
            values = [p[k] for p in parts]
            if k in ("device","group"):
                increments = [int(v.max(initial=-1))+1 for v in values]
                offsets = np.cumsum([0]+increments[:-1])
                values = [v+offset for v,offset in zip(values,offsets,strict=True)]
            elif k == "endpoints":
                values = [v+offset for v,offset in zip(values,channels_offset,strict=True)]
            fields[k] = torch.from_numpy(np.concatenate(values))
        fields["sample"] = torch.from_numpy(np.repeat(np.arange(len(parts)), [len(p["x"]) for p in parts]))
        out[name] = fields
    out["label"] = torch.as_tensor([s["label"] for s in samples], dtype=torch.float32)
    out["sidecar"] = [{"row":s["row"],"time_us":s["time_us"],"window_start":s["window_start"]} for s in samples]
    return out
