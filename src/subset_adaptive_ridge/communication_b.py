"""Passively inventory and project bounded, self-contained mirror observations."""
import argparse
from collections import Counter
from pathlib import Path
import struct
import sys
import zlib

import numpy as np

from replay_b import DATA, WORK, load_indices, save
from reconstruct import frames, hash_file, load

US = 1_000_000
NAMES = ("ethernet", "arp", "ipv4_tcp", "iec_tcp", "iec_payload_up", "iec_payload_down",
         "iec_syn", "iec_fin_rst", "iec_empty_ack", "asdu_up", "asdu_down", "cot_periodic",
         "cot_spontaneous", "cot_activation", "cot_confirmation", "cot_termination",
         "type_measurement", "type_single_point", "type_command", "test_or_negative",
         "bound_first_object", "payload_unframed", "payload_bytes")
POS = {name: i for i, name in enumerate(NAMES)}


class CRCReader:
    def __init__(self, stream):
        self.stream = stream
        self.crc = 0

    def read(self, size):
        data = self.stream.read(size)
        self.crc = zlib.crc32(data, self.crc)
        return data


def scan(path, times, registry, expected):
    slots = {tuple(map(int, address.split("."))) for item in registry for address in item.get("addresses", [])}
    out = np.zeros((len(times), len(NAMES)), np.int32)
    observed = np.zeros(len(times), bool)
    combined, count, endpoints = Counter(), Counter(), set()
    exchanges = []
    first = last = None
    with path.open("rb") as stream:
        checked = CRCReader(stream)
        for stamp, _, frame in frames(checked, count):
            if first is None:
                first = stamp
            last = stamp
            row = int(np.searchsorted(times, stamp))
            if row >= len(times) or stamp <= times[0] - US:
                continue
            z = out[row]
            z[POS["ethernet"]] += 1
            shift = 14
            etype = frame[12:14]
            if etype == b"\x81\x00":
                etype, shift = frame[16:18], 18
            if etype == b"\x08\x06":
                z[POS["arp"]] += 1
            if etype != b"\x08\x00":
                continue
            ip = frame[shift:]
            if len(ip) < 20 or ip[9] != 6 or int.from_bytes(ip[6:8], "big") & 0x3fff:
                continue
            tcp = ip[(ip[0] & 15) * 4:int.from_bytes(ip[2:4], "big")]
            if len(tcp) < 20:
                continue
            z[POS["ipv4_tcp"]] += 1
            sport, dport = struct.unpack_from("!HH", tcp)
            if 2404 not in (sport, dport):
                continue
            up = sport == 2404
            peer = ip[12:16] if up else ip[16:20]
            endpoints.add(peer)
            z[POS["iec_tcp"]] += 1
            flags = tcp[13]
            payload = tcp[(tcp[12] >> 4) * 4:]
            z[POS["iec_syn"]] += bool(flags & 2)
            z[POS["iec_fin_rst"]] += bool(flags & 5)
            z[POS["iec_empty_ack"]] += not payload and bool(flags & 16)
            if not payload:
                continue
            z[POS["iec_payload_up" if up else "iec_payload_down"]] += 1
            z[POS["payload_bytes"]] += len(payload)
            offset = 0
            while offset + 2 <= len(payload):
                length = payload[offset + 1] + 2
                if payload[offset] != 104 or not (6 <= length <= 255) or offset + length > len(payload):
                    break
                apdu = payload[offset:offset + length]
                offset += length
                if length < 12 or apdu[2] & 1:
                    continue
                asdu = apdu[6:]
                typ, cot = asdu[0], asdu[2] & 63
                coa = int.from_bytes(asdu[4:6], "little")
                ioa = int.from_bytes(asdu[6:9], "little") if len(asdu) >= 9 else -1
                z[POS["asdu_up" if up else "asdu_down"]] += 1
                combined[(typ, cot, up)] += 1
                for code, name in ((1,"cot_periodic"),(3,"cot_spontaneous"),(6,"cot_activation"),
                                   (7,"cot_confirmation"),(10,"cot_termination")):
                    z[POS[name]] += cot == code
                z[POS["type_measurement"]] += typ in (9,11,13,34,35,36)
                z[POS["type_single_point"]] += typ in (1,30)
                z[POS["type_command"]] += typ in list(range(45,52)) + list(range(58,65))
                z[POS["test_or_negative"]] += bool(asdu[2] & 192)
                z[POS["bound_first_object"]] += (coa, ioa) in slots
                if typ in (45,46,47,48,49,50,51) and (coa, ioa) in slots and cot in (6,7,10):
                    exchanges.append((stamp, int.from_bytes(peer, "big"), coa, ioa, typ, cot, up, bool(asdu[2] & 192)))
            z[POS["payload_unframed"]] += offset != len(payload)
        assert f"{checked.crc:08x}" == expected["crc32"].lower() and path.stat().st_size == expected["size"]
    if first is not None:
        observed = (times >= first + US) & (times <= last)
    row = np.asarray(sorted(exchanges), dtype=np.int64).reshape(-1, 8)
    stats = dict(source=str(path), crc=f"{checked.crc:08x}", frame_count=count["frames"],
                 bound_slots=len(slots), observed_endpoints=len(endpoints),
                 asdu_type_cot_direction=[(int(t), int(c), bool(up), int(n)) for (t,c,up),n in sorted(combined.items())])
    return out, observed, row, stats


def exchange_features(exchanges, time):
    """Match local requests and real confirmations by bound object and source."""
    features = np.zeros((len(time), 4), np.float32)
    latest = {}
    for stamp, peer, coa, ioa, typ, cot, upstream, bad in exchanges:
        if not time[0] <= stamp <= time[-1] or bad:
            continue
        row = np.searchsorted(time, stamp)
        key = (peer, coa, ioa, typ)
        if cot == 6 and not upstream:
            latest[key] = stamp
            features[row, 0] += 1
        elif upstream and key in latest and stamp - latest[key] <= 15 * US:
            features[row, 1 if cot == 7 else 2] += 1
            features[row, 3] += (stamp - latest[key]) / US
    return features


def project(frame, a, b):
    data = frame["count"][a:b].astype(np.float32)
    visible = frame["visible"][a:b].copy()
    visible[0] = False
    paired = exchange_features(frame["exchanges"], frame["time"][a:b])
    use = [POS[k] for k in ("arp","iec_tcp","iec_payload_up","iec_payload_down","iec_empty_ack",
                            "asdu_up","asdu_down","cot_periodic","cot_spontaneous","cot_activation",
                            "cot_confirmation","type_command","test_or_negative","bound_first_object","payload_unframed")]
    x = np.column_stack((data[:, use], paired))
    valid = np.r_[0, np.cumsum(visible)]
    lag = np.maximum(0, np.arange(len(x)) + 1 - 15)
    sum_x = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(np.where(visible[:, None], x, 0), axis=0)])
    count = valid[1:] - valid[lag]
    avg = np.divide(sum_x[1:] - sum_x[lag], count[:, None], out=np.full(x.shape, np.nan), where=count[:, None] == 15)
    return np.where(visible[:, None], avg, np.nan).astype(np.float32)


def run(site, raw_root):
    scene = "01-Basic" if site == "01" else "02-Semiurban"
    indices = load_indices(site)
    for run in ("train", "test"):
        normal = "normal_" if run == "train" else ""
        source = DATA / scene / run
        entry = load(source / "recording.json")
        name, note = next((name, note) for name,note in entry["source_members"].items() if name.endswith(".pcap"))
        path = raw_root / scene / name
        time = indices[normal + "time"]
        result, visible, exchanges, stats = scan(path, time, load(source / "channel_registry.json"), note)
        WORK.mkdir(exist_ok=True)
        save(WORK / f"{site}-{run}-wire.npz", time=time, count=result, visible=visible, exchanges=exchanges, names=NAMES)
        from splits import dump
        dump(WORK / f"{site}-{run}-wire.json", stats)
        print(site, run, stats["frame_count"], sum(x[-1] for x in stats["asdu_type_cot_direction"]), len(exchanges), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("site", choices=("01","02"))
    p.add_argument("raw_root", type=Path)
    opts = p.parse_args()
    run(opts.site, opts.raw_root)
