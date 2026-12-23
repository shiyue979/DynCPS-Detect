"""Read S10-B assets and replay S10-A scopes for normal-representation models."""
import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "B"))
import evaluate_b as b
from replay_b import DATA, WORK as B_WORK, Recording, Segment, all_spans, frozen_model, load_indices, path_for, play, save, summaries
from physics_b import as_block
from inputs import receipt
from normal_inputs_b import asof_state
from enriched_b import states
from evidence import UNIT_BASE

WORK = HERE / "work"
RESULT = HERE / "results"
CASE = ("clean", "loss25_23", "loss75_23")
ROLES = ("fit", "bank", "calibration", "confirmation")


def asset(site, run, span, case="clean"):
    return WORK / "input" / path_for(site, run, span, case).name


def choose(site):
    """Use Fit coverage and valid spread to choose up to eight devices per unit."""
    fit = b.array(B_WORK / "normal_interface" / f"{site}-fit-receipt_stream.npz")
    slot = fit["slot"]
    names = fit["names"]
    groups = np.array([s.split("|")[-2] for s in fit["sem"]])
    accepted = fit["row"] >= 209
    med, scale, support = np.full((3,len(names)), np.nan)
    edges = np.searchsorted(slot, np.arange(len(names)+1))
    for j, (a,z) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        values = fit["x"][a:z][accepted[a:z]]
        if len(values) < 150:
            continue
        q, center, high = np.quantile(values, [.10,.50,.90])
        if high-q <= max(1e-8, 1e-6*abs(center)):
            continue
        med[j], scale[j], support[j] = center, high-q, len(values)
    chosen = []
    for group in ("VOLT","WATT","AMPERE","VAR"):
        options = np.flatnonzero((groups==group)&np.isfinite(scale))
        seen = set()
        for j in options[np.argsort(-support[options],kind="stable")]:
            if fit["device"][j] in seen:
                continue
            chosen.append(j)
            seen.add(fit["device"][j])
            if len(seen)==8:
                break
    pick=np.array(chosen,dtype=int)
    if len(pick)<8:
        raise ValueError("Insufficient eligible Fit channels")
    prior=b.array(B_WORK/"physical"/f"{site}-B4-parameters.npz")
    np.testing.assert_array_equal(names,prior["names"])
    return dict(names=names[pick],sem=fit["sem"][pick],device=fit["device"][pick],unit=groups[pick],
                center=med[pick],scale=scale[pick],support=support[pick],archive_dynamics=prior["Selected"][pick],
                archive_scale=prior["scale"][pick])


def cur_coordinates(view, rows, params, normal):
    names=normal["slot_names"]
    sem=normal["semantic"]
    roster={s["key"]:j for j,s in enumerate(view.slots)}
    ids=np.array([roster[k] for k in names])
    units=np.array([UNIT_BASE.get(s.split("|")[-2],1.) for s in sem])
    absolute=states(view,rows,ids,units,params["fit"][2][ids])
    dep=(absolute-normal["center"])/normal["scale"]
    group=[np.ones(len(sem),bool),*(np.char.find(sem,k)>=0 for k in ("|VOLT|","|WATT|","|AMPERE|"))]
    return np.column_stack([d for m in group if m.any()
                            for d in (summaries(absolute[:,m]),summaries(dep[:,m]))]).astype(np.float32)


def scopes(p, case):
    keys=("outer_evaluation_replay_spans",) if case!="clean" else (
        "outer_evaluation_replay_spans","outer_refit_replay_spans","inner_train_replay_spans","inner_validation_replay_spans")
    mixed=sorted({tuple(map(int,span)) for key,value in p.items() if key.endswith(keys) for span in value})
    normal=[(int(p["normal_"+r][0]),int(p["normal_"+r][-1])+1) for r in ROLES]
    return mixed,normal if case=="clean" else []


def execute(site, cases):
    (WORK/"input").mkdir(parents=True,exist_ok=True)
    roster=choose(site)
    save(WORK / f"{site}-roster.npz", **roster)
    p=load_indices(site)
    scene="01-Basic" if site=="01" else "02-Semiurban"
    params,_,_=frozen_model(site)
    normal=b.array(B_WORK/"enriched"/f"{site}-state-normal.npz")
    for run in ("train","test"):
        rec=Recording(DATA/scene/run)
        rec._report_period=params["fit"][2]
        slot={s["key"]:i for i,s in enumerate(rec.slots)}
        canonical=np.array([slot[k] for k in roster["names"]])
        meta=dict(names=roster["names"],sem=roster["sem"],canonical=canonical,coa=rec.coas[canonical])
        for case in cases:
            mixed,pure=scopes(p,case)
            spans=pure if run=="train" else mixed
            for k,span in enumerate(spans,1):
                out=asset(site,run,span,case)
                if out.exists():
                    continue
                a,z=span
                if case=="clean":
                    seg=as_block(rec,span)
                else:
                    owner=np.full(len(rec.times),-1,np.int8)
                    owner[a:z]=0
                    delivered=play(Segment("S10C",rec,owner,np.arange(a,z)),case)
                    seg=as_block(delivered,span)
                frame=asof_state(seg,seg.rows,canonical)
                tape=receipt(seg,seg.rec,meta)
                ages=(tape["time"][:,None]-frame["receipt_us"])/1e6
                x=(frame["value"]-roster["center"])/roster["scale"]
                # Cap numerical input magnitude while preserving the original state coordinates.
                x=np.clip(x,-35,35).astype(np.float32)
                actual=np.clip((tape["x"]-roster["center"][tape["slot"]])/roster["scale"][tape["slot"]],-35,35)
                B=(b.array(B_WORK/"enriched"/path_for(site,run,span).name)["B"] if case=="clean" else
                   cur_coordinates(seg.rec,seg.rows,params,normal))
                np.testing.assert_array_equal(seg.rows,np.arange(a,z))
                assert np.all(tape["t"]<=tape["time"][tape["row"]])
                save(out,row=seg.rows,time=tape["time"],X=x,age=np.where(frame["slot_mask"],ages,np.nan).astype(np.float32),
                     new=frame["new_receipt"],epoch=frame["epoch"],B=B,receipt_time=tape["t"],
                     receipt_row=tape["row"],receipt_slot=tape["slot"],receipt_epoch=tape["epoch"],receipt_x=actual)
                if k%20==0 or k==len(spans):
                    print(site,case,run,k,len(spans),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site",choices=("01","02"))
    parser.add_argument("--cases",nargs="+",choices=CASE,default=["clean"])
    args=parser.parse_args()
    execute(args.site,args.cases)
