"""Fit on the independent normal Fit role, then project frozen recording scopes."""
import argparse

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from data_c import CASE, ROLES, WORK, RESULT, asset, b, load_indices, save, scopes
from linear_c import block_fit, dynamic, dynamic_features, static_features, static_fit
from nonlinear_c import EPOCHS, SEED, groups_for, infer_normal, load_state, prepared, train_normal
from splits import digest, dump


def normal_loc(p, which):
    rows=p["normal_"+which]
    return (int(rows[0]),int(rows[-1])+1)


def bank_control(site, p, full, roster, groups):
    bank=b.array(asset(site,"train",normal_loc(p,"bank")))
    selected=np.r_[groups[0][:4],groups[1][:4]] if len(groups)>1 else groups[0]
    matched=block_fit(full,roster,selected,2)
    _,_,joint=dynamic(bank,matched)
    _,_,diag=dynamic(bank,matched,True)
    raw=bank["receipt_time"][np.isin(bank["receipt_slot"],selected)]
    scope=np.sort(raw)>=bank["time"][209]
    known=scope&np.isfinite(joint[:,0])&np.isfinite(diag[:,0])
    def result(name,err,kind):
        z=err[known,0]/err[known,1]
        return dict(site=site,model=name,scope=kind,seconds=len(bank["time"])-209,pairs=len(z),
                    mae=float(np.mean(np.abs(err[known,0]))),rmse=float(np.sqrt(np.mean(err[known,0]**2))),
                    z_rms=float(np.sqrt(np.mean(z*z))),mean_abs_cross=float(np.mean(np.abs(err[known,2]))),
                    empirical90=float(np.mean(np.abs(z)<=1.644854)),
                    gaussian_nll=float(np.mean(.5*np.log(2*np.pi)+np.log(err[known,1])+.5*z*z)))
    rows=[result("full-covariance",joint,"normal_bank"),result("diagonal-posterior",diag,"normal_bank")]
    b.write_csv(RESULT/f"{site}-linear-bank.csv",rows)
    return matched


def project(site,family,cases):
    folder=WORK/family
    folder.mkdir(parents=True,exist_ok=True)
    RESULT.mkdir(exist_ok=True)
    p=load_indices(site)
    fit_path=asset(site,"train",normal_loc(p,"fit"))
    fit=b.array(fit_path)
    roster=b.array(WORK/f"{site}-roster.npz")
    y=fit["X"][209:]
    model_path=RESULT/f"{site}-{family}.joblib"
    if model_path.exists():
        model=joblib.load(model_path)
        assert model["fit_hash"]==digest(fit_path)
    elif family=="linear":
        units=list(dict.fromkeys(roster["unit"]))
        groups=[np.flatnonzero(roster["unit"]==u) for u in units]
        with threadpool_limits(limits=2):
            model=dict(static=static_fit(y,roster["device"]),
                       blocks=[block_fit(y,roster,g,min(2,len(g))) for g in groups])
            model["joint_control"]=bank_control(site,p,y,roster,groups)
    else:
        group=groups_for(roster["device"])
        checkpoints,history=train_normal(fit,group)
        model=dict(group=group,checkpoint=checkpoints,seed=SEED)
        b.write_csv(RESULT/f"{site}-N2-fit-log.csv",history)
    model.update(fit_role="normal_fit",fit_hash=digest(fit_path),names=roster["names"],
                 fit_rows_sha256=b.row_hash(fit["row"][209:]))
    if not model_path.exists():
        joblib.dump(model,model_path,compress=3)
    notes=[]
    nets={epoch:load_state(model["checkpoint"][epoch]) for epoch in EPOCHS} if family=="nonlinear" else {}
    for case in cases:
        mixed,normal=scopes(p,case)
        for run,spans in (("train",normal),("test",mixed)):
            for i,span in enumerate(spans,1):
                input_path=asset(site,run,span,case)
                dest=folder/input_path.name
                if dest.exists():
                    continue
                item=b.array(input_path)
                if family=="linear":
                    with threadpool_limits(limits=2):
                        values=static_features(item["X"],model["static"])
                        values["Dynamic"]=dynamic_features(item,model["blocks"])
                else:
                    values={"nn_input":prepared(item),"nn_support":np.isfinite(item["X"]).any(1)}
                    for epoch,net in nets.items():
                        z,res=infer_normal(net,item,model["group"])
                        values[f"Hidden{epoch}"]=z
                        values[f"Residual{epoch}"]=res
                save(dest,row=item["row"],**{k:np.asarray(v,dtype=bool if v.dtype==bool else np.float32) for k,v in values.items()})
                if i%15==0 or i==len(spans):
                    print(site,family,case,run,i,len(spans),flush=True)


if __name__=="__main__":
    task=argparse.ArgumentParser(description=__doc__)
    task.add_argument("site",choices=("01","02"))
    task.add_argument("family",choices=("linear","nonlinear"))
    task.add_argument("--cases",nargs="+",choices=CASE,default=list(CASE))
    opts=task.parse_args()
    project(opts.site,opts.family,opts.cases)
