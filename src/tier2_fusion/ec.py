"""S10-EC. Only two new LR heads, without changing the frozen branches."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"EB"))
import eb
from eb import e,d,np,pd,joblib,read,save,US,anchor,ranking,periods,notification,digest,defaultdict
from attribute import TN,TG
from mechanism import names
from threadpoolctl import threadpool_limits
from time import perf_counter
OUT=HERE/"results"
DATA=OUT/"evidence"
DATA.mkdir(exist_ok=True,parents=True)
SITES=("01","02")
LANES=("B","R","T","F-core","P","Minus","Clean")
KEEP=np.array([i<12 or (i-12)%8 in (0,4,5,6) for i in range(36)])
COLS={"Minus":np.arange(36)!=31,"Clean":KEEP}
assert TN[31]=="H180_support_per_device" and KEEP.sum()==24
FILT={"Positive15":("Positive",15),"Positive30":("Positive",30),"BRF15":("BRF",15),"BRF30":("BRF",30),"Clean15":("CleanPos",15),"Clean30":("CleanPos",30)}
FULL=("T","Minus","Clean","Positive","MinusPos","CleanPos","BRF","Positive15","Positive30","Clean30","BRF30","SoftT","Max","PFsoft","R","P")
ALL=FULL+("CleanSoft","Clean15","BRF15")
def path(s,o,tag):
    return DATA/f"{s}-{o:02d}-{tag}.npz"
def flush(s,out):
    for k,r in out.items():pd.DataFrame(r).to_csv(OUT/f"{s}-{k}.csv",index=False,encoding="utf-8-sig")
def fit(train,p,rows,key,ref):
    rows=rows[(p["label"][rows]==0)|p["sustained"][rows]]
    np.testing.assert_array_equal(rows,ref["rows"])
    ix=d.b.subset(train,rows)
    x=train["T"][ix][:,COLS[key]]
    y=p["sustained"][rows].astype(int)
    w=d.b.weights(y,p["event"][rows])
    sc=d.b.TrainScale().fit(x)
    if key=="Clean":sc.missing_columns[:]=False
    model=d.b.LogisticRegression(C=.003,solver="lbfgs",max_iter=350,random_state=42)
    with threadpool_limits(limits=2):
        model.fit(sc.transform(x),y,sample_weight=w)
    assert model.n_iter_[0]<350
    return dict(model=model,scale=sc,arm=key,rows=rows,train_sha256=d.b.row_hash(rows),columns=np.flatnonzero(COLS[key]),weights=w)
def project(f,models):
    extra={k:f["T"][:,mask] for k,mask in COLS.items()}
    return np.column_stack((eb.project(f,models[:5]),*[d.b.predict(extra,h) for h in models[5:]]))
def describe_model(out,s,o,i,key,models):
    for lane,head in zip(LANES,models):
        sc=head["scale"]
        idx=np.arange(len(sc.value_columns))
        if lane in ("T","Clean","Minus"):
            idx=np.flatnonzero(COLS.get(lane,np.ones(36,bool)))
            labels=np.array(TN)[idx]
        elif lane in ("B","R"):labels=names(lane,len(idx))
        elif lane=="P":labels=np.r_[names("B",len(idx)-6),names("R",6)]
        else:labels=np.array([f"wire_{v}" for v in (0,1,2,3,4,14)]+["scan","risk","top","mean","absolute_miss","peer_rate","peer_jitter"])
        idx=idx[sc.value_columns];labels=labels[sc.value_columns]
        flags=sc.missing_columns
        fields=np.r_[labels,np.char.add("NA_",labels[flags])]
        ids=np.r_[idx,idx[flags]]
        beta=head["model"].coef_[0]
        assert len(fields)==len(beta)
        for j,field in enumerate(fields):
            out["weights"].append(dict(site=s,fold=o,inner=i,head=lane,training=key,sha=head["train_sha256"],field=field,
              original_col=ids[j],column=j,missing=j>=len(idx),beta=beta[j],intercept=head["model"].intercept_[0],
              center=sc.center[j] if j<len(idx) else None,scale=sc.scale[j] if j<len(idx) else None))
def thresholds(scores,rate):
    out=[]
    for x in scores.T:
        finite=np.sort(x[np.isfinite(x)])
        out.append(finite[max(0,len(finite)-1-int(len(x)*rate))] if len(finite) else np.inf)
    return np.array(out)
def combine(t,raw,z,c,arms):
    v={"T":raw[:,2],"Minus":raw[:,5],"Clean":raw[:,6],"R":raw[:,1],"P":raw[:,4],
       "Max":d.fixed(z[:,:2],"max"),"BRF":d.fixed(z[:,[0,1,3]],"positive"),"PFsoft":eb.combine(z,c,"PFsoft")}
    for name,j in (("Positive",2),("MinusPos",5),("CleanPos",6)):
        f=z[:,[0,1,j,3]]
        v[name]=d.fixed(f,"positive")
        if j!=5:
            f[:,2]=c[j]*np.tanh(np.maximum(f[:,2],0)/c[j])
            v["SoftT" if j==2 else "CleanSoft"]=d.fixed(f,"positive")
    history={}
    for k,(parent,w) in FILT.items():
        if k not in arms:continue
        v[k],h=eb.filt(t,v[parent],w)
        history.update({k+"_"+name:y for name,y in h.items()})
    return eb.matrix(v,arms),history
def train(s,o,p,out):
    prefix=f"o{o:02d}"
    pack,_,paths=eb.getheads(s,o)
    base=read(eb.path(s,o,"oof"))
    for path0 in [*paths,ROOT/f"HOW-S10-A_{s}_Indices.npz",eb.path(s,o,"oof")]:
        out["sources"].append(dict(site=s,fold=o,file=path0.relative_to(ROOT).as_posix(),sha=digest(path0)))
    rows=base["row"];normal=base["normal"]
    assert not np.isin(rows,p[prefix+"_outer_evaluation"]).any()
    cal=d.frame(s,"train",d.normal_span(p,"calibration"))
    refs=[];inners=[];heads={};z=np.zeros((len(rows),7))
    for i in range(4):
        key=prefix+(f"_i{i:02d}_inner_train" if i else "_outer_refit")
        f=d.join(s,p,key)
        models=list(pack[i])
        for name in COLS:
            start=perf_counter()
            model=fit(f,p,p[key],name,models[2])
            models.append(model)
            out["training"].append(dict(site=s,fold=o,inner=i,head=name,key=key,n=len(model["rows"]),
                npos=p["sustained"][model["rows"]].sum(),sha=model["train_sha256"],iterations=model["model"].n_iter_[0],
                param_norm=np.linalg.norm(model["model"].coef_),seconds=perf_counter()-start))
        heads[i]=models
        describe_model(out,s,o,i,key,models)
        a=project(cal,models)
        m,v=anchor(a[209:])
        refs.append((a,(a-m)/v,m,v))
        if i:
            val=prefix+f"_i{i:02d}_inner_validation"
            f=d.join(s,p,val)
            mask=base["inner"]==i
            np.testing.assert_array_equal(rows[mask],p[val])
            ix=d.b.subset(f,rows[mask])
            raw=project(f,models)
            norm=(raw-m)/v
            z[mask]=norm[ix]
            inners.append((mask,f["time"],raw,norm,ix))
    np.testing.assert_allclose(z[:,:5],base["z"],atol=1e-9,equal_nan=True)
    c=[]
    for j,lane in enumerate(LANES):
        ok=normal&np.isfinite(z[:,j])
        q=np.quantile(z[ok,j],.99) if ok.sum()>=1000 else np.nan
        c.append(max(1.,q) if np.isfinite(q) else 3.)
        out["caps"].append(dict(site=s,fold=o,lane=lane,n=ok.sum(),q99=q,cap=c[-1],sha=d.b.row_hash(rows[ok])))
    c=np.array(c)
    np.testing.assert_allclose(c[:5],base["c"])
    oof=np.full((len(rows),len(ALL)),np.nan);mapped=oof.copy()
    centers=[];scales=[]
    for i,(raw,norm,m,v) in enumerate(refs):
        ca,_=combine(cal["time"],raw,norm,c,ALL)
        med,scale=anchor(ca[209:])
        centers.append(med);scales.append(scale)
        if i:
            mask,t,rx,nx,ix=inners[i-1]
            y,_=combine(t,rx,nx,c,ALL)
            oof[mask]=y[ix]
            mapped[mask]=(y[ix]-med)/scale*scales[0]+centers[0]
        for j,k in enumerate(ALL):
            out["scales"].append(dict(site=s,fold=o,inner=i,arm=k,median=med[j],scale=scale[j],
                 q99=np.nanquantile(ca[209:,j],.99),outer_ratio=scales[0][j]/scale[j]))
    cuts=np.array([thresholds(mapped[normal],rate) for rate in (.01,.05)])
    assert (cuts[0]>=cuts[1]).all()
    outer=d.join(s,p,prefix+"_outer_refit")
    ro=project(outer,heads[0])
    m,v=refs[0][2:]
    scores,_=combine(outer["time"],ro,(ro-m)/v,c,ALL)
    train=scores[d.b.subset(outer,rows[normal])]
    for j,k in enumerate(ALL):
        if k in eb.ALL:
            jj=eb.ALL.index(k)
            np.testing.assert_allclose(oof[:,j],base["raw"][:,jj],atol=1e-8,equal_nan=True)
            np.testing.assert_allclose(cuts[0,j],base["c1"][jj],atol=1e-8)
        x=mapped[normal,j];r=train[:,j]
        for l in (0,1):
            out["thresholds"].append(dict(site=s,fold=o,arm=k,budget=(1,5)[l],cut=cuts[l,j],n=len(x),finite=np.isfinite(x).sum(),
                oof_rate=(x>cuts[l,j]).mean(),refit_rate=(r>cuts[l,j]).mean(),q99=np.nanquantile(x,.99),refit99=np.nanquantile(r,.99),
                raw_gap=np.nanmedian(abs(r-oof[normal,j])),mapped_gap=np.nanmedian(abs(r-x)),sha=d.b.row_hash(rows[normal])))
    save(path(s,o,"oof"),row=rows,inner=base["inner"],normal=normal,time=p["time"][rows],z=z,
          score=oof,mapped=mapped,train_refit=train,arms=np.array(ALL),caps=c,cuts=cuts,medians=np.array(centers),scales=np.array(scales),
          branch_centers=np.array([r[2] for r in refs]),branch_scales=np.array([r[3] for r in refs]))
    joblib.dump(dict(models=heads,lanes=LANES,calibration=refs,columns=COLS,arms=ALL,caps=c,cuts=cuts),DATA/f"{s}-{o:02d}-models.joblib",compress=3)
    return heads[0],m,v,c,cuts,centers[0],scales[0]
def dual(t,tier1,score,cuts):
    q=np.isfinite(tier1)
    a1=np.where(q,(tier1>0).astype(int),-1).astype(np.int8)
    fired=notification(t,a1==1)[1]
    a2=np.where(np.isfinite(score)[None,:,:],score[None,:,:]>cuts[:,None,:],-1).astype(np.int8)
    agreement=np.where((a2<0)|(a1[None,:,None]<0),-1,a2==a1[None,:,None]).astype(np.int8)
    return a1,fired,a2,agreement
def run(s):
    p=d.load_indices(s)
    out=defaultdict(list)
    for o in range(1,7):
        models,m,v,c,cuts,med,scale=train(s,o,p,out)
        for case in d.CASES:
            arms=ALL if case=="clean" else FULL
            f=d.join(s,p,f"o{o:02d}_outer_evaluation",case)
            r=f["row"];t=f["time"]
            old=read(eb.path(s,o,case))
            np.testing.assert_array_equal(old["row"],r)
            raw=project(f,models);z=(raw-m)/v
            np.testing.assert_allclose(raw[:,:5],old["raw"],rtol=0,atol=1e-8,equal_nan=True)
            scores,hist=combine(t,raw,z,c,arms)
            for j,k in enumerate(arms):
                if k in old["arms"]:
                    np.testing.assert_allclose(scores[:,j],old["score"][:,list(old["arms"]).index(k)],atol=1e-8,equal_nan=True)
            n=len(arms)
            ref=read(d.RESULT/"predictions"/f"{s}-{o:02d}-{case}-Ref.npz")
            tier1=f["Ref"]
            np.testing.assert_allclose(tier1,ref["score"],equal_nan=True)
            a1,notice,a2,agreement=dual(t,tier1,scores,cuts[:,:n])
            np.testing.assert_array_equal(a1==1,ref["native_active"])
            np.testing.assert_array_equal(notice,ref["native_notice"])
            eligible=d.evaluation_mask(p,o,case,r)
            np.testing.assert_array_equal(eligible,ref["eligible"])
            save(path(s,o,case),row=r,time=t,eligible=eligible,event=p["event"][r],label=p["label"][r],sustained=p["sustained"][r],
                 tier1=tier1,a1=a1,notice=notice,a2=a2,agreement=agreement,score=scores,arms=np.array(arms),raw=raw,z=z,med=med[:n],scale=scale[:n],
                 cut=cuts[:,:n],T=f["T"],B=f["B"],R=f["Ridge"],F=f["F-core"],new=f["new_physical"],report=f["report_miss_level"],
                 segment=eb.starts(t),**hist)
            out["reproduction"].append(dict(site=s,fold=o,case=case,n=len(r),T_max_diff=np.nanmax(abs(raw[:,2]-old["raw"][:,2])),
               positive_max_diff=np.nanmax(abs(scores[:,3]-old["score"][:,list(old["arms"]).index("Positive")])),
               native_mismatch=(notice!=ref["native_notice"]).sum()))
        print(s,o,"done",flush=True)
    flush(s,out)
if __name__=="__main__":run(sys.argv[1])
