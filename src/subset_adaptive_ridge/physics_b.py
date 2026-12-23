"""GeCo component exchange, HOW-10B state replay and normal trajectory geometry."""
import argparse
import sys
import warnings

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numba import njit

from replay_b import (ROOT, WORK, DATA, Recording, Segment, all_spans, frozen_model,
                      load_indices, maximum, path_for, save, scoped_view)
sys.path[:0] = [str(ROOT / name) for name in ("HOW-09E", "HOW-10A", "HOW-10B")]
from baselines import GeCo
from study_inputs import observed, slot_order
from inputs import binding, receipt, array
from dynamics import CHOICES, ix, normalize, normref, score_grid
from probes import weight_index
from state_model import aggregate, banks, project, receipts, references


def as_block(rec, span):
    a, b = span
    view = scoped_view(rec, a, b)
    rows = np.arange(a,b)
    owner = np.full(len(rec.times), -1, np.int8)
    owner[rows] = 0
    return Segment("S10B", view, owner, rows)


def state_input(seg, model, site):
    meta = binding("02" if site == "02" else "A", model, seg.rec)
    return {**meta, **receipt(seg, seg.rec, meta), "bounds": np.zeros(len(seg.rows), dtype=int)}


def fit_state(local, site):
    if site == "02":
        return array(ROOT / "HOW-10B/work/02_parameters.npz")
    center, scale = normref(local, ix(local))
    family, trial = score_grid(local, normalize(local, center, scale), ix(local))
    selected = np.full((len(center), 3), np.nan)
    for semantic in np.unique(local["sem"]):
        choice = [item for item in trial if item["semantic"] == semantic]
        if choice:
            kind = min(choice, key=lambda item: item["nll_tuning"])["family"]
            use = local["sem"] == semantic
            selected[use] = family[kind][use]
        use = (local["sem"] == semantic) & np.isfinite(scale)
        if use.any():
            floor = np.where(np.isfinite(local["base"][use]), .0001 * local["base"][use],
                             .01 * np.median(scale[use]))
            selected[use, 2] = np.maximum(selected[use, 2], (floor / scale[use]) ** 2)
    params = dict(names=local["names"], center=center, scale=scale, Selected=selected)
    reference, tape = references(local, params)
    params.update(reference)
    index = weight_index(local)
    local_values, cover, *_ = aggregate(local, params, tape, index)
    return dict(**params, device_names=index[0], device_index=index[1], fixed_weight=index[2],
                local_bank=banks(local_values, cover))


@njit(cache=True)
def system_cusum(values):
    state = 0.
    score = np.full(len(values), np.nan)
    for i, val in enumerate(values):
        if np.isfinite(val):
            state = min(1., max(0., state + val))
            score[i] = state
        else:
            state = 0.
    return score


@njit(cache=True)
def local_cusum(values):
    state = np.zeros(values.shape[1])
    score = np.full(len(values), np.nan)
    for i in range(len(values)):
        for j in range(values.shape[1]):
            val = values[i,j]
            if np.isfinite(val):
                state[j] = min(1., max(0., state[j] + val))
                if not np.isfinite(score[i]) or state[j] > score[i]:
                    score[i] = state[j]
            else:
                state[j] = 0.
    return score


def controlled_cusum(x, epochs, frozen):
    old, new = x[:-1], x[1:]
    a, b = frozen["parameters"].T
    available = np.isfinite(old)&np.isfinite(new)&(epochs[1:]==epochs[:-1])&(epochs[1:]>=0)
    drift, h = frozen["drift"], frozen["threshold"]
    raw = (np.abs(new-(old*a+b))-drift-1e-10)/np.maximum(np.maximum(h,drift),1e-10)
    return np.r_[np.nan,local_cusum(np.where(available,raw,np.nan))]


def system_max(x):
    result = maximum(x)
    return np.where(np.isfinite(result), result, np.nan)


def fit_geometry(x, names, semantic):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, median, hi = np.nanquantile(x[209:], [.25, .5, .75], axis=0)
    spread = hi - lo
    coverage = np.isfinite(x[209:]).mean(0)
    chosen = []
    for label in np.unique(semantic):
        elig = np.flatnonzero((semantic == label) & (coverage >= .90) & (spread > 1e-8))
        chosen.extend(elig[np.argsort(-coverage[elig], kind="stable")[:2]])
    entries = []
    for j in chosen:
        windows = sliding_window_view((x[209:,j] - median[j])/spread[j], 30)
        windows = windows[np.isfinite(windows).all(1)][::3]
        if len(windows) < 80:
            continue
        centroid = windows.mean(0)
        _, _, basis = np.linalg.svd(windows-centroid, full_matrices=False)
        entries.append((j, centroid, basis[:3]))
    return median, np.maximum(spread, np.maximum(np.abs(median)*1e-5, 1e-8)), entries


def geometry_projections(x, median, scale, entries, epochs):
    cols = []
    for j, center, basis in entries:
        windows = sliding_window_view((x[:,j]-median[j])/scale[j], 30)
        offset = windows - center
        generations = sliding_window_view(epochs[:,j],30)
        ready = np.isfinite(windows).all(1) & (generations == generations[:,:1]).all(1) & (generations[:,0]>=0)
        compressed = offset @ basis.T
        out = np.column_stack((np.abs(windows[:, -1]), np.linalg.norm(compressed,axis=1),
                               np.linalg.norm(offset-compressed@basis,axis=1)))
        out[~ready] = np.nan
        cols.append(np.vstack((np.full((29,3),np.nan),out)))
    if not cols:
        return np.full((len(x),3),np.nan)
    return np.column_stack([system_max(np.column_stack([v[:,j] for v in cols])) for j in range(3)])


def peer_level(x, med, spread, target, peers):
    z=(x[:,peers]-med[peers])/spread[peers]
    q=np.isfinite(z).sum(1)
    center=np.divide(np.nansum(z,axis=1),q,out=np.full(len(x),np.nan),where=q>=3)
    value=(x[:,target]-med[target])/spread[target]
    return center,value


def peer_fit(x, median, spread, semantic, device, indices):
    model={}
    for slot in indices:
        peers=np.flatnonzero((semantic==semantic[slot])&(device!=device[slot])&np.isfinite(spread))
        if len(peers)<3:
            continue
        context,actual=peer_level(x,median,spread,slot,peers)
        use=np.isfinite(context)&np.isfinite(actual)
        use[:209]=False
        if use.sum()<80 or np.std(context[use])<1e-4:
            continue
        a,b=np.linalg.lstsq(np.column_stack((np.ones(use.sum()),context[use])),actual[use],rcond=None)[0]
        residual=actual[use]-a-b*context[use]
        scale=max(.10,float(np.quantile(np.abs(residual),.9)))
        model[int(slot)]=(peers,a,b,scale)
    return model


def peer_score(x, median, spread, model):
    if not model:
        return np.full(len(x),np.nan),np.full(len(x),np.nan)
    conditioned=[]; matched=[]
    for slot,(peers,a,b,scale) in model.items():
        env,y=peer_level(x,median,spread,slot,peers)
        conditioned.append(np.abs(y-a-b*env)/scale)
        matched.append(np.where(np.isfinite(env),np.abs(y-a)/scale,np.nan))
    return system_max(np.column_stack(conditioned)),system_max(np.column_stack(matched))


def geco_projections(geco, x, start, epochs, median, scale, stable, device):
    native = geco.score(x, start)
    native[~np.isfinite(x)] = np.nan
    a, b = geco.parameters.T
    mean = np.divide(b, 1-a, out=np.full(len(a),np.nan), where=stable)
    old, new = x[:-1], x[1:]
    both = np.isfinite(old) & np.isfinite(new) & (epochs[:-1]==epochs[1:]) & (epochs[1:]>=0)
    residual = new - geco.equation.calc([old], a, b)
    change = new-old
    displacement = (1-a)*(old-mean)
    qualified = both & stable
    np.testing.assert_allclose(residual[qualified], (change+displacement)[qualified], rtol=2e-7, atol=1e-7)
    drift = np.maximum(geco.drift, 1e-10)
    width = np.maximum(np.maximum(geco.threshold,geco.drift),1e-10)
    choices = {}
    for key, value, use in (
        ("GeCo-abs-r", np.abs(residual), both),
        ("GeCo-r-drift", np.abs(residual)/drift, both),
        ("GeCo-increment", (np.abs(residual)-geco.drift-1e-10)/width, both),
        ("GeCo-stable-full", np.abs(residual)/drift, qualified),
        ("GeCo-stable-change", np.abs(change)/drift, qualified),
        ("GeCo-stable-state", np.abs(displacement)/drift, qualified),
        ("GeCo-median-level", np.abs(new-median)/scale, both)):
        choices[key] = np.r_[np.nan,system_max(np.where(use,value,np.nan))]
    choices["GeCo"] = system_max(native)
    choices["GeCo-system-CUSUM"] = system_cusum(choices["GeCo-increment"])
    devices = []
    for d in np.unique(device):
        part = native[:,device==d]
        n = np.isfinite(part).sum(1)
        devices.append(np.divide(np.nansum(part,axis=1),n,out=np.full(len(x),np.nan),where=n>0))
    choices["GeCo-device-mean-max"] = system_max(np.column_stack(devices))
    choices["GeCo-observed"] = np.isfinite(x).mean(1)
    return choices


def run(site, conditional=False):
    scene = "01-Basic" if site == "01" else "02-Semiurban"
    indices = load_indices(site)
    mixed, normal = all_spans(indices,"outer")
    params, _, _ = frozen_model(site)
    content = params["model"]
    names = np.asarray(content.registry["slot_names"], dtype=str)
    semantic = np.asarray(content.registry["sem"],dtype=str)
    out = WORK / "physical"
    out.mkdir(parents=True,exist_ok=True)
    normal_rec = Recording(DATA / scene / "train")
    fit_seg = as_block(normal_rec,normal[0])
    canonical = slot_order(fit_seg.rec,names)
    x, _, floor = observed(fit_seg.rec,fit_seg,canonical)
    device = np.array([k.split(":")[0] for k in names])
    if conditional:
        import joblib
        geometry = array(out/f"{site}-trajectory-parameters.npz")
        raw = array(out/f"{site}-geco-parameters.npz")
        median, spread = raw["median"],raw["spread"]
        conditional_model = peer_fit(x,median,spread,semantic,device,geometry["slots"])
        joblib.dump(dict(model=conditional_model,median=median,scale=spread,roster=names),
                    out/f"{site}-conditional-params.joblib",compress=3)
        for recording, grouped in (("train",normal),("test",mixed)):
            rec = normal_rec if recording=="train" else Recording(DATA / scene / recording)
            for span in grouped:
                seg=as_block(rec,span)
                ids=slot_order(seg.rec,names)
                x,_,_=observed(seg.rec,seg,ids)
                session, seen=seg.rec.sessions.at(seg.rec.coas[ids],seg.rec.times[seg.rows,None])
                epoch=np.where(seen&(session["state"]==1),session["epoch"],-1)
                target=out/path_for(site,recording,span).name
                score,paired=peer_score(x,median,spread,conditional_model)
                local=controlled_cusum(x,epoch,raw)
                stored=array(target)
                stored.update(GeCo_conditioned_state=score,GeCo_conditioned_matched_static=paired)
                stored["GeCo-controlled-local-CUSUM"]=local
                save(target,**stored)
        print(site,"conditional normal reference",len(conditional_model),"targets",flush=True)
        return
    if site == "02":
        archived = array(ROOT / "HOW-09E/work/geco_02.npz")
        np.testing.assert_array_equal(archived["names"][:len(names)],names)
        from attribution_s08 import module
        geco = GeCo.__new__(GeCo)
        geco.equation = module(ROOT / "experiments/GeCo/R4/run_input/framework/ids/geco/equations.py","s10_geco_eq").SUM
        for name in ("base","valid","parameters","drift","threshold"):
            setattr(geco,name,archived[name][:len(names)])
    else:
        t = x[209:]
        geco = GeCo(t,np.zeros(len(t),dtype=int),len(names))
    median, spread, trajectory = fit_geometry(x,names,semantic)
    slope = geco.parameters[:,0]
    stable = geco.valid & (np.abs(slope)<.995) & np.isfinite(median) & (np.isfinite(x).sum(0)>=80)
    geco_parameters = {k:getattr(geco,k) for k in ("base","valid","parameters","drift","threshold")}
    save(out / f"{site}-geco-parameters.npz",names=names,stable=stable,
         near_unit=np.abs(1-slope)<=.005,nonstationary_slope=np.abs(slope)>=1,
         median=median,spread=spread,**geco_parameters)
    save(out / f"{site}-trajectory-parameters.npz", names=names,
         slots=np.array([j for j,_,_ in trajectory],dtype=int),
         center=np.asarray([v for _,v,_ in trajectory]), basis=np.asarray([v for *_,v in trajectory]))
    print(site,"GeCo","valid",int(geco.valid.sum()),"stable",int(stable.sum()),"PASAD channels",len(trajectory),flush=True)
    state = fit_state(state_input(fit_seg,content,site),site)
    save(out/f"{site}-B4-parameters.npz",**state)
    index = state["device_names"],state["device_index"],state["fixed_weight"]
    for recording, grouped in (("train",normal),("test",mixed)):
        rec = normal_rec if recording=="train" else Recording(DATA / scene / recording)
        for span in grouped:
            a,b = span
            path = out/path_for(site,recording,span).name
            if path.exists():
                continue
            seg = as_block(rec,span)
            ids = slot_order(seg.rec,names)
            values, _, boundary = observed(seg.rec,seg,ids)
            session, seen = seg.rec.sessions.at(seg.rec.coas[ids],seg.rec.times[seg.rows,None])
            epochs = np.where(seen & (session["state"]==1),session["epoch"],-1)
            scores = geco_projections(geco,values,boundary,epochs,median,spread,stable,device)
            geom = geometry_projections(values,median,spread,trajectory,epochs)
            scores.update({f"PASAD-{k}":geom[:,i] for i,k in enumerate(("level","projection","residual"))})
            state_frame = state_input(seg,content,site)
            np.testing.assert_array_equal(state_frame["names"],state["names"])
            tape = receipts(state_frame,state)
            level, cover, *_ = aggregate(state_frame,state,tape,index)
            cuts = params["content_cut"]
            base_path = path_for(site,recording,span)
            if not base_path.exists():
                # Native M1 is combined downstream after the exact role projection.
                m1 = np.full(len(seg.rows),np.nan)
            else:
                with np.load(base_path) as base:
                    m1 = base["S2"][:,0]
            state_scores, _, _ = project(level,cover,index,state["local_bank"],m1/cuts-1.)
            scores.update(state_scores)
            save(path,time=seg.rec.times[seg.rows],row=seg.rows,**scores)
            print(site,recording,a,b,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("site",choices=("01","02"))
    p.add_argument("--conditional",action="store_true")
    args=p.parse_args()
    run(args.site,args.conditional)
