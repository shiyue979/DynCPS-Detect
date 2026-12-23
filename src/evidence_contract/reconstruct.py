"""Reconstruct passive Sherlock v3 evidence from complete mirrored captures."""
import argparse
from collections import Counter
import gzip
import hashlib
import heapq
import importlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import time
from zipfile import ZipFile

import numpy as np

PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parent
FROZEN = WORKSPACE / "HOW-02_Unified_Device_Representation"
SCENES = {"01-Basic": "n302", "02-Semiurban": "n406"}
US = 1_000_000
ROWS = np.dtype([("t", "<i8"), ("slot", "<i4"), ("value", "<f8"), ("q", "<i2"),
                 ("flag", "u1"), ("coa", "<u2"), ("peer", "<u4"), ("ioa", "<u4")])
STAMP = re.compile(rb'^\{"timestamp"\s*:\s*([0-9.]+),')
LABEL = re.compile(rb'"malicious"\s*:\s*(false|true|"[^"]*")\s*\}\s*$')


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def assets():
    m = load(FROZEN / "HOW-02_Frozen_Manifest.json")
    historical = Path(next(iter(m["acceptance"]["historical_protocol"]["files"]))).parents[1]
    sys.path.insert(0, str(WORKSPACE / "HOW-03_Runtime_Evidence_Availability"))
    sys.path.insert(0, str(historical))
    return m, historical, importlib.import_module("replay_normal_evidence"), importlib.import_module("check_observability")


class Flow:
    """Retain undecodable TCP suffixes and bounded out-of-order segments."""
    def __init__(self, seq, counts):
        self.seq = seq
        self.pending = {}
        self.data = bytearray()
        self.counts = counts
        self.syn = None
        self.blocked = False
        self.ready = 0

    def feed(self, seq, payload, now):
        if self.blocked:
            return
        relative = (seq - self.seq + (1 << 31)) % (1 << 32) - (1 << 31)
        if relative + len(payload) <= 0:
            self.counts["retransmission"] += 1
            return
        if relative > 0:
            self.counts["out_of_order"] += 1
            if seq in self.pending:
                first, _ = self.pending[seq]
                if not (first.startswith(payload) or payload.startswith(first)):
                    self.counts["conflicting_pending"] += 1
                    self.blocked = True
                elif len(payload) > len(first):
                    self.pending[seq] = (payload, now)
            else:
                self.pending[seq] = (payload, now)
            if len(self.pending) > 4096:
                self.counts["blocked_gap"] += 1
                self.blocked = True
                self.pending.clear()
            return
        self.append(payload[-relative:])
        self.ready = max(self.ready, now)
        # Every APDU released after a reordered segment waits for the gap.
        while self.pending:
            def offset(key):
                return (key - self.seq + (1 << 31)) % (1 << 32) - (1 << 31)
            key = min(self.pending, key=offset)
            start = offset(key)
            if start > 0:
                break
            tail, stamp = self.pending.pop(key)
            if len(tail) + start > 0:
                self.append(tail[-start:])
                self.ready = max(self.ready, stamp)
        while len(self.data) >= 2:
            length = self.data[1] + 2
            if self.data[0] != 0x68 or not 6 <= length <= 255:
                self.counts["unframed_direction"] += 1
                self.blocked = True
                return
            if len(self.data) < length:
                return
            packet = bytes(self.data[:length])
            del self.data[:length]
            if length >= 12 and not packet[2] & 1:
                yield self.ready, packet[6:]

    def append(self, payload):
        self.data.extend(payload)
        self.seq = (self.seq + len(payload)) % (1 << 32)


def frames(source, counts):
    header = source.read(24)
    if header[:4] != b"\xd4\xc3\xb2\xa1" or struct.unpack_from("<I", header, 20)[0] != 1:
        raise ValueError("Expected little-endian microsecond Ethernet PCAP")
    heap = []
    maximum = 0
    while record := source.read(16):
        s, u, size, orig = struct.unpack("<IIII", record)
        data = source.read(size)
        if len(data) != size or size != orig:
            raise ValueError("Truncated PCAP frame")
        t = s * US + u
        counts["frames"] += 1
        counts["reversal_us"] = max(counts["reversal_us"], maximum - t)
        maximum = max(maximum, t)
        heapq.heappush(heap, (t, counts["frames"], data))
        while heap and heap[0][0] <= maximum - 1000:
            yield heapq.heappop(heap)
    while heap:
        yield heapq.heappop(heap)


def capture(source, slot_map, writer, old, historical):
    counts, types, flows, first, last = Counter(), Counter(), {}, None, None
    for stamp, _, frame in frames(source, counts):
        if last is not None and stamp < last:
            raise ValueError("PCAP timestamp disorder beyond reorder buffer")
        if first is None:
            first = stamp
        last = stamp
        etype = frame[12:14]
        shift = 14
        if etype == b"\x81\x00":
            etype, shift = frame[16:18], 18
        if etype != b"\x08\x00":
            continue
        ip = frame[shift:]
        if len(ip) < 20 or ip[9] != 6:
            continue
        if int.from_bytes(ip[6:8], "big") & 0x3fff:
            counts["fragmented_ipv4"] += 1
            continue
        tcp = ip[(ip[0] & 15) * 4:int.from_bytes(ip[2:4], "big")]
        if len(tcp) < 20:
            continue
        sport, dport, seq = struct.unpack_from("!HHI", tcp)
        if 2404 not in (sport, dport):
            continue
        src, dst = ip[12:16], ip[16:20]
        key, reverse = (src, dst, sport, dport), (dst, src, dport, sport)
        flags = tcp[13]
        payload = tcp[(tcp[12] >> 4) * 4:]
        flow = flows.get(key)
        if flags & 2:
            if flow is None or flow.syn != seq:
                if not flags & 16:
                    prior = flows.pop(reverse, None)
                    if prior and prior.pending:
                        counts["unresolved_gap_at_reset"] += 1
                if flow and flow.pending:
                    counts["unresolved_gap_at_reset"] += 1
                flows[key] = flow = Flow((seq + 1) % (1 << 32), counts)
                flow.syn = seq
                counts["tcp_syn_directions"] += 1
            seq = (seq + 1) % (1 << 32)
        if payload:
            if flow is None:
                flows[key] = flow = Flow(seq, counts)
                counts["midstream_directions"] += 1
            peer = int.from_bytes(src if sport == 2404 else dst, "big")
            for ready, asdu in flow.feed(seq, payload, stamp):
                typ, _, cot = asdu[:3]
                types[str(typ)] += 1
                if sport == 2404 and typ in historical.SIZES:
                    reports = old.parse_monitor(asdu, typ, historical)
                    for addr, value, quality in reports:
                        stamp_row(writer, slot_map, ready, addr, peer, value, quality,
                                  1 if cot & 0xc0 == 0 and quality == 0 and typ in (1, 13) and math.isfinite(value) else 0,
                                  bool(typ == 13 and cot & 63 == 1))
                if dport == 2404 and typ == 45 and cot == 6:
                    for addr, value in old.single_commands(asdu):
                        stamp_row(writer, slot_map, ready, addr, peer, value, None, 2, False)
        if flags & 4:
            for direction in (key, reverse):
                end = flows.pop(direction, None)
                if end and end.pending:
                    counts["unresolved_gap_at_reset"] += 1
    counts["unresolved_gap_at_end"] = sum(bool(f.pending) for f in flows.values())
    counts["incomplete_apdu_at_end"] = sum(bool(f.data) and not f.blocked for f in flows.values())
    return first, last, dict(counts), dict(types)


def stamp_row(writer, mapping, stamp, address, peer, value, quality, flag, periodic):
    slot = mapping.get(address)
    if slot is not None:
        coa, ioa = address.split(".")
        writer.add((stamp, slot, value, -1 if quality is None else quality,
                    flag | (4 if periodic else 0), int(coa), peer, int(ioa)))


class Chunks:
    def __init__(self, directory, seconds):
        self.directory = directory
        self.interval = seconds * US
        self.rows = []
        self.block = None
        self.index = []

    def add(self, row):
        block = row[0] // self.interval
        if block != self.block:
            self.flush()
            self.block = block
        self.rows.append(row)

    def flush(self):
        if not self.rows:
            return
        name = f"receipts_{self.block}.npz"
        array = np.array(self.rows, dtype=ROWS)
        np.savez_compressed(self.directory / name, events=array)
        self.index.append(dict(name=name, rows=len(array), first_us=int(array["t"][0]), last_us=int(array["t"][-1])))
        self.rows.clear()


def ipal_index(archive, name):
    stamps, labels = [], []
    with gzip.open(archive.open(name)) as f:
        for i, line in enumerate(f):
            head, tail = STAMP.match(line), LABEL.search(line[-160:])
            if head is None or tail is None:
                raise ValueError(f"Unexpected IPAL format in row {i} of {name}")
            stamps.append(round(float(head[1]) * US))
            labels.append(json.loads(tail[1]))
    timestamps = np.asarray(stamps, dtype=np.int64)
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("IPAL timestamp ordering differs from frozen row index")
    return timestamps, labels


def relation_roster(scene, side, point, hist, registry, fields, old):
    if side == "train" or scene == "01-Basic":
        all_fields = fields if side == "train" else [
            dict(r, run=f"{scene}/train") for r in fields if r["run"] == f"{scene}/test"]
        return old.static_relations(scene, point, hist, registry, all_fields)
    line = old.read_json(hist / "semiurban_confirmation_v1/threshold_lock.json")["roster_test"]
    trans = load(hist / "semiurban_transformer_development_v1/development_lock.json")
    roster = line + trans["test_roster"]
    known = {(r["ioa"], r["device_id"], r["semantic_id"]) for r in fields if r["run"] == f"{scene}/{side}"}
    by_id = {r["id"].rsplit("/", 1)[-1]: r for r in registry if r["scene"] == scene and "terminal_voltage" in r["family"]}
    for rel in roster:
        static = by_id[rel["id"]]
        rel["family"] = static["family"]
        for item, source in zip(rel["inputs"], json.loads(static["inputs"]), strict=True):
            assert (item["address"], source["device_id"], source["semantic_id"]) in known
            assert point[item["address"]]["element"] == item["element"]
            assert point[item["address"]]["unit"] == "PER_UNIT"
    return roster


def rebuild(scene, side, dest, seconds, metadata, hist, old, parser):
    done = dest / "recording.json"
    if done.exists():
        if load(done)["chunk_seconds"] != seconds:
            raise ValueError(f"Chunk setting differs from completed recording: {dest}")
        print(f"Reusing completed {scene}/{side}", flush=True)
        return
    dest.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    source = Path(next(x["path"] for x in metadata["acceptance"]["archive_lineage"] if x["scene"] == scene))
    vantage = SCENES[scene]
    raw = f"{scene}/raw/{side}"
    pcap = f"{raw}/pcap/switch-{vantage}-pcap-mir2.pcap"
    state = f"{scene}/{side}.{vantage}.state.gz"
    point_name = f"{raw}/data-point-map.json"
    ccx = f"{raw}/control-center.zip"
    with ZipFile(source) as z:
        point = json.loads(z.read(point_name))
        fields = old.table(FROZEN / "scenario_feature_mapping.csv")
        registry = old.table(FROZEN / "relation_registry.csv")
        slots, addr = {}, {}
        for r in fields:
            if r["run"] != f"{scene}/{side}" or r["status"] != "mapped":
                continue
            slot = slots.setdefault(r["raw_field"], dict(key=r["raw_field"], device=r["device_id"],
                                    semantic=r["semantic_id"], addresses=[], index=len(slots)))
            c = r["ioa"]
            slot["addresses"].append(c)
            addr[c] = slot["index"]
        relation = relation_roster(scene, side, point, hist, registry, fields, old)
        for r in relation:
            for key in (r["readback"], r["command"], *(x["address"] for x in r["inputs"])):
                if key not in addr:
                    raise ValueError(f"Missing frozen slot for {key} in {r['id']}")
        roster = list(slots.values())
        for s in roster:
            s["coas"] = sorted({int(a.split(".")[0]) for a in s["addresses"]})
        print(f"{scene}/{side}: scanning {z.getinfo(pcap).file_size:,} PCAP bytes", flush=True)
        writer = Chunks(dest, seconds)
        with z.open(pcap) as fp:
            first, last, counts, types = capture(fp, addr, writer, old, parser)
        writer.flush()
        print(f"{scene}/{side}: {sum(c['rows'] for c in writer.index):,} mapped receipt objects; indexing CCX and IPAL", flush=True)
        t, labels = ipal_index(z, state)
        sessions = old.connection_events(z, ccx, math.ceil(last / US) + 1)
        members = {n: dict(size=z.getinfo(n).file_size, crc32=f"{z.getinfo(n).CRC:08x}")
                   for n in (pcap, state, point_name, ccx)}
    np.save(dest / "decisions_us.npy", t)
    write_json(dest / "labels_sidecar.json", labels)
    write_json(dest / "channel_registry.json", roster)
    write_json(dest / "relation_registry.json", relation)
    write_json(dest / "sessions.json",
               [[t, int(coa), int.from_bytes(ip, "big"), status] for t, coa, ip, status in sessions])
    try:
        import psutil
        peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
    except ImportError:
        peak = None
    write_json(done, dict(scene=scene, run=side, source_members=members, capture_start_us=first,
                         capture_end_us=last, decision_rows=len(t), slots=len(slots), relations=len(relation),
                         chunk_seconds=seconds, chunks=writer.index, parser=counts, asdu_types=types,
                         wall_s=time.perf_counter()-start, peak_working_set_bytes=peak,
                         snapshot_role="IPAL supplies decision row and isolated label; values remain in original member"))
    print(f"{scene}/{side}: {len(t):,} decisions, {len(relation)} registered relations, {time.perf_counter()-start:.1f}s", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, default=PROJECT / "runtime_data")
    cli.add_argument("--chunk-seconds", type=int, default=300)
    cli.add_argument("--recordings", nargs="+",
                     choices=[f"{scene}/{side}" for scene in SCENES for side in ("train", "test")])
    opts = cli.parse_args()
    m, hist, old, parser = assets()
    order = opts.recordings or [f"{scene}/{side}" for scene in SCENES for side in ("train", "test")]
    for recording in order:
        scene, side = recording.split("/")
        rebuild(scene, side, opts.dataset / scene / side, opts.chunk_seconds, m, hist, old, parser)


if __name__ == "__main__":
    main()
