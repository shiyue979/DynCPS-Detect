"""Slot-state and uncensored innovation projections for the supervised probe groups."""
import argparse
import warnings

import numpy as np

from replay_b import (DATA, ROOT, WORK, Recording, all_spans, frozen_model, load_indices,
                      path_for, receipts, save, scoped_view, summaries)
from evidence import CLOCK, UNIT_BASE, physical_states


def max_and_mean(n, row, values):
    keep = np.isfinite(values)
    row, values = row[keep], values[keep]
    peak = np.full(n,-np.inf)
    np.maximum.at(peak,row,values)
    count = np.bincount(row,minlength=n)
    total = np.bincount(row,weights=values,minlength=n)
    mean = np.divide(total,count,out=np.full(n,np.nan),where=count>0)
    return np.column_stack((np.where(count>0,peak,np.nan),mean))


def states(rec, rows, lookup, units, period):
    return physical_states(rec,rows,lookup,units,period,CLOCK.HISTORY-1)[0]


def execute(site, prefix_cache=False):
    out = WORK / "enriched"
    out.mkdir(parents=True,exist_ok=True)
    test, normal = all_spans(load_indices(site),"all")
    model, _, _ = frozen_model(site)
    registry = model["model"].registry
    names = registry["slot_names"]
    semantics = np.asarray(registry["sem"], dtype=str)
    units = np.array([UNIT_BASE.get(s.split("|")[-2],1.) for s in semantics])
    scene = "01-Basic" if site=="01" else "02-Semiurban"
    normal_rec = Recording(DATA/scene/"train")
    canonical = {s["key"]:i for i,s in enumerate(normal_rec.slots)}
    lookup = np.array([canonical[k] for k in names])
    f,t = normal[0]
    all_fit = states(scoped_view(normal_rec,f,t),np.arange(f,t),lookup,units,model["fit"][2][lookup])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        lo, med, hi = np.nanquantile(all_fit[209:], [.10,.5,.90],axis=0)
    spread = np.maximum(hi-lo, 1e-4)
    del all_fit
    save(out/f"{site}-state-normal.npz", slot_names=np.asarray(names,dtype=str), semantic=semantics, center=med, scale=spread)
    for run, spans in (("train",normal),("test",test)):
        rec = normal_rec if run=="train" else Recording(DATA/scene/run)
        local_map = {s["key"]:i for i,s in enumerate(rec.slots)}
        lookup = np.array([local_map[k] for k in names])
        longest={}
        if run=="test" and prefix_cache:
            for a,b in spans:
                longest[a]=max(b,longest.get(a,b))
            spans=sorted(spans,key=lambda span:(span[0],-span[1]))
        for i, span in enumerate(spans,1):
            path = out/path_for(site,run,span).name
            if path.exists():
                continue
            a,b = span
            rows = np.arange(a,b)
            wider=out/path_for(site,run,(a,longest.get(a,b))).name
            if wider!=path and wider.exists():
                with np.load(wider,allow_pickle=False) as prior:
                    np.testing.assert_array_equal(prior["row"][:b-a],rows)
                    save(path,row=rows,B=prior["B"][:b-a],C=prior["C"][:b-a])
                continue
            view = scoped_view(rec,a,b)
            owner = np.full(len(rec.times),-1,np.int8)
            owner[rows] = 0
            absolute = states(view,rows,lookup,units,model["fit"][2][lookup])
            departure = (absolute-med)/spread
            selected = [np.ones(len(semantics),bool)]
            selected.extend(np.char.find(semantics, s)>=0 for s in ("|VOLT|","|WATT|","|AMPERE|"))
            B = np.column_stack([part for mask in selected if mask.any()
                                 for part in (summaries(absolute[:,mask]),summaries(departure[:,mask]))])
            del absolute,departure
            batch, valid, z, center, width = receipts(view,owner,rows,model)
            raw = np.where(np.isfinite(z),batch.target-center,np.nan)
            C = np.column_stack([max_and_mean(len(rows),batch.row,value)
                                 for value in (raw,-raw,np.abs(raw),z,-z,np.abs(z))])
            save(path,row=rows,B=B.astype(np.float32),C=C.astype(np.float32))
            if i%10==0 or i==len(spans):
                print(site,run,i,len(spans),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("site",choices=("01","02"))
    p.add_argument("--prefix-cache",action="store_true")
    args=p.parse_args()
    execute(args.site,args.prefix_cache)
