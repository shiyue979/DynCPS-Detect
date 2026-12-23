"""Use the existing S01 causal projection on a registered S10 role."""
from argparse import ArgumentParser
from copy import copy
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "HOW-S02"), str(ROOT / "HOW-S03"), str(ROOT / "HOW-S01")]
from s02_shared import DATA, Recording, frozen_model, install, save
from evidence import CLOCK, project
from pipeline import Lookup
from study_inputs import Segment, play


def scoped_view(rec, start, stop):
    """Clip measurement and command input and take a boundary transport-state snapshot."""
    left, right = rec.times[start], rec.times[stop - 1]
    view = copy(rec)
    for attr in ("raw", "applied", "commands"):
        source = getattr(rec, attr)
        use = (source.rows["t"] >= left) & (source.rows["t"] <= right)
        ids = source.keys[use] // source.span
        setattr(view, attr, Lookup(source.rows[use], ids, source.start, source.span, sorted_rows=True))
    view.valid = view.applied.rows
    sessions = rec.sessions
    ids = np.unique(sessions.keys // sessions.span)
    snapshot, known = sessions.at(ids, left)
    snapshot = snapshot[known].copy()
    snapshot["t"] = left
    ids = ids[known]
    use = (sessions.rows["t"] > left) & (sessions.rows["t"] <= right)
    view.sessions = Lookup(np.concatenate((snapshot, sessions.rows[use])),
                           np.r_[ids, sessions.keys[use] // sessions.span], sessions.start, sessions.span)
    view.labels = None
    view._training_history = None
    return view


def frames(site, owner, role, spans, case="clean", smoke_rows=None, run="test"):
    scene = {"01": "01-Basic", "02": "02-Semiurban"}[site]
    params, _, _ = frozen_model(site)
    rec = Recording(DATA / scene / run)
    if len(owner) != len(rec.times) or CLOCK.HISTORY != 30:
        raise ValueError("Unexpected recording or frozen history length")
    rec._report_period = params["fit"][2]
    all_rows = np.flatnonzero(owner == role)
    if case.startswith(("loss15_", "loss40_")):
        from augment import scoped_block_loss
        label, seed = case.split("_")
        rec, _ = scoped_block_loss(rec, owner == role, int(label[4:]) / 100, int(seed))
    else:
        rec = play(Segment("S10", rec, owner, all_rows), case)
    for a, b in spans:
        if not np.all(owner[a:b] == role):
            raise ValueError("Replay span crosses a role boundary")
        if smoke_rows is not None:
            b = min(b, a + smoke_rows)
        rows = np.arange(a, b)
        local = scoped_view(rec, a, b)
        floor, ceiling = rec.times[a], rec.times[b - 1]
        for tape in (local.raw, local.commands, local.applied, local.sessions):
            assert np.all((tape.rows["t"] >= floor) & (tape.rows["t"] <= ceiling))
        frame = project(local, owner, rows, params, pressure=False)
        np.testing.assert_array_equal(frame["time"], rec.times[rows])
        yield dict(row=rows, **frame)
        if smoke_rows is not None:
            break


def replay_plan(pack, key):
    if key.startswith("normal_"):
        label = key.removeprefix("normal_")
        role = ("fit", "bank", "calibration", "confirmation").index(label)
        rows = pack[key]
        return pack["normal_owner"], role, [(int(rows[0]), int(rows[-1]) + 1)], "train"
    if "_seed" in key:
        owner = pack[key + "_owner"]
        cuts = np.r_[0, np.flatnonzero(owner[1:] != owner[:-1]) + 1, len(owner)]
        spans = [(a, b) for a, b in zip(cuts[:-1], cuts[1:], strict=True) if owner[a] == 0]
        return owner, 0, spans, "test"
    prefix, name = key.split("_", 1)
    if name.startswith("i"):
        inner, name = name.split("_", 1)
        prefix += "_" + inner
    role = {"outer_refit": 0, "outer_evaluation": 1, "inner_train": 0, "inner_validation": 1}[name]
    return pack[prefix + "_owner"], role, pack[key + "_replay_spans"], "test"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("site", choices=("01", "02"))
    parser.add_argument("role_key", help="Outer/inner role, a scale prefix, or normal_calibration")
    parser.add_argument("--case", default="clean")
    parser.add_argument("--indices", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-rows", type=int)
    args = parser.parse_args()
    with np.load(args.indices / f"HOW-S10-A_{args.site}_Indices.npz") as pack:
        owner, role, replay_spans, run = replay_plan(pack, args.role_key)
    if args.case.startswith(("loss15_", "loss40_")) and (role != 0 or run != "test"):
        parser.error("Training augmentation is reserved for a mixed-recording fitting role")
    if args.smoke_rows is not None and args.smoke_rows < 2:
        parser.error("Smoke replay requires at least two consecutive rows")
    args.output.mkdir(parents=True, exist_ok=True)
    install()
    for i, frame in enumerate(frames(args.site, owner, role, replay_spans, args.case, args.smoke_rows, run)):
        path = args.output / f"{args.site}_{args.role_key}_{args.case}_{i:02d}.npz"
        save(path, **frame)
        print(f"{path.name}: {len(frame['row'])} decisions; {np.isfinite(frame['Ref']).sum()} known Ref scores", flush=True)
