from rural import *
from copy import copy
from pipeline import Lookup
from receipt_perturbations import admitted,allowed_deliveries
import gc
def restricted(rec,rows):
 a=rec.raw.rows;time=t[rows];j=np.searchsorted(time,a['t']);first=np.r_[True,np.diff(rows)!=1];b=time[np.maximum.accumulate(np.where(first,np.arange(len(time)),0))]
 use=(j<len(time))&(a['t']>=b[np.minimum(j,len(time)-1)])
 x=copy(rec);raw=a[use];x.raw=Lookup(raw,raw['slot'],x.start,x.span,sorted_rows=True)
 x.valid,_=admitted(raw);x.applied=Lookup(x.valid,x.valid['slot'],x.start,x.span,sorted_rows=True)
 x._training_history=None
 return x
def scenario(rec,blocks,rows,c,seed):
 if c!='jitter':return h.perturb(rec,blocks,rows,c,seed)
 # Preserve the full link/knot dimensions of the historical simulator. Apply role checks before admission.
 a=rec.raw.rows;u=a['t'];ss=a['slot'];spec=ts.previous.CFG['jitter'];step=spec['knot_spacing_seconds']*US
 link=np.searchsorted(links,(a['peer'].astype('i8')<<16)+rec.coas[ss]);phase,frac=np.divmod(u-rec.start,step)
 grid=np.random.default_rng(seed).uniform(0,spec['maximum_seconds']*US,size=(len(links),maxphase+2))
 delay=np.rint(grid[link,phase]+frac/step*(grid[link,phase+1]-grid[link,phase])).astype(np.int64)
 tt=u+delay;keep=(delay==0)|allowed_deliveries(rec,blocks,u,tt,ss)
 actual=a[keep].copy();actual['t']=tt[keep]
 v=copy(rec);v.raw=Lookup(actual,actual['slot'],v.start,v.span)
 v.valid,v.conflicts=admitted(actual);v.applied=Lookup(v.valid,v.valid['slot'],v.start,v.span,sorted_rows=True);v._training_history=None
 return v
def init():
 global links,maxphase
 rec=record();a=rec.raw.rows
 links=np.unique((a['peer'].astype('i8')<<16)+rec.coas[a['slot']])
 maxphase=int((a['t'].max()-rec.start)//(ts.previous.CFG['jitter']['knot_spacing_seconds']*US))
 print('links',len(links),maxphase,flush=True);return rec
def build(rec,o,i):
 k=tag(o,i);path=M/f'{k}-clocks.joblib';beg=time.time()
 if path.exists():return get_model(path)
 blocks=p[k+'_normal'];fit=h.fit_transform(rec,blocks);rec._report_period=fit[2]
 registry=h.device_registry(rec,fit);rows=nr(o,i,'fit',29);bank=nr(o,i,'bank',29)
 sub=restricted(rec,merged(p[k+'_fit']));interest=h.interest(rec,fit)
 print(k,'fit',len(interest[0]),len(interest[1]),flush=True)
 if i==0:
  batch=h.CLOCK.receipt_batch(sub,blocks,rows,fit,registry)
  tree=h.CLOCK.Quantiles(batch,registry['sem']);del batch
  base=h.fit_reference(h.read_inputs(sub,blocks,rows,fit,('persistence',)),registry['sem'])
  model=h.BoundContent(registry,tree,base)
 else:model=None
 risk=None
 for c in h.NORMAL:
  v=scenario(sub,blocks,rows,c,12097)
  tape=h.CachedTape(v,rows,fit,*interest)
  if risk is None:risk=ts.Risk(len(tape.group_codes),ts.P['p2_run_max_evaluated'],tape.period_class)
  ts.update_risk(tape,tape.background('G0'),risk)
  del tape,v
 risk.finish()
 print(k,'risk',round(time.time()-beg,1),flush=True)
 proto=dict(model=model,fit=fit,risk=risk)
 sub=restricted(rec,merged(p[k+'_bank']))
 if not i:
  _,(raw,support),_=model.project(sub,blocks,bank,fit)
  model.banks={'M1':h.CLOCK.tails(raw,support,h.device_types(registry))}
 frames=[h.project_report(scenario(sub,blocks,bank,c,12109),bank,proto,False)[0][0] for c in h.NORMAL]
 scan=h.empirical_bank(frames);proto['scan']=scan
 if not i:
  scored=nr(o,i,'cal',29);sub=restricted(rec,merged(p[k+'_cal']))
  def content(view):
   _,(raw,support),_=model.project(view,blocks,scored,fit)
   return h.CLOCK.map_tail(raw,support,model.banks['M1']).max(1),(support>0).any(1)
  clean,available=content(sub);budget=int(h.CFG['normal_budget']*len(scored))
  cut=h.anchor.cutoff(clean,budget);scale=max(1.,float(np.ptp(np.quantile(clean[available],[.25,.75]))))
  left=0;tails=[]
  for c in h.NORMAL:
   v=scenario(sub,blocks,scored,c,12121);score,available=content(v);active=available&(score>=cut)
   report=h.project_report(v,scored,proto,False)[0][0];val,ok=h.rarity(report,scan)
   left+=budget-int(active.sum());tails.append(val[~active&ok])
  proto.update(content_cut=cut,content_scale=scale,process_cut=ts.cutoff(np.concatenate(tails),max(0,left)),report_scale=1.)
 store_model(proto,path)
 print(k,'model',len(scan),round(time.time()-beg,2),flush=True);return proto
def apply(rec,o,i,name,model,ab,content=False):
 k=tag(o,i);dest=W/f'{k}-{name}-clock.npz'
 if dest.exists():return
 rows=merged(ab);fit=model['fit'];rec._report_period=fit[2];view=restricted(rec,rows)
 tape=h.CachedTape(view,rows,fit,*h.interest(view,fit))
 bg=tape.background('G0');local,_=h.p2_source(tape,bg,model['risk']);pr,w=h.rc.system(local)
 ok=w>=0;u=np.arange(len(rows));rate=bg.rate[u,np.maximum(w,0)];jit=bg.jitter[u,np.maximum(w,0)]
 g=np.searchsorted(ts.P['miss_bands'],rate,side='right');j=np.searchsorted(ts.P['irregular_bands'],jit,side='right')
 scan,pq=h.rarity((pr,ok,g*(len(ts.P['irregular_bands'])+1)+j),model['scan'])
 ps=np.where(pq,scan,np.nan);_,top,mean,_=h.finite_stats(local)
 missed=np.where(ok,h.rc.system(tape.p0.absolute)[0],np.nan)
 report=np.column_stack((ps,np.where(ok,pr,np.nan),top,mean,missed,np.where(ok,rate,np.nan),np.where(ok,jit,np.nan)))
 z=dict(report=report,row=rows,completed=tape.p0.qualification["completed"].sum(1))
 del tape
 if content:
  blocks=np.full(n,-1,int);blocks[rows]=0;tree=model['model'];reg=tree.registry
  batch=h.CLOCK.receipt_batch(view,blocks,rows,fit,reg)
  signed=h.signed_innovation(tree.tree,batch);shared=np.isfinite(signed)&np.isfinite(h.CLOCK.persistence(batch,tree.reference))
  raw,supp,*_=h.CLOCK.aggregate(batch,abs(signed),reg,shared)
  bank=tree.banks['M1'];hb=np.zeros(len(reg['names']),bool);hb[[a for a,*_ in bank]]=True
  score=h.finite_stats(np.where((supp>0)&hb,h.CLOCK.map_tail(raw,supp,bank),np.nan))[0]
  margin=np.fmax((score-np.nextafter(model['content_cut'],-np.inf))/model['content_scale'],ps-model['process_cut'])
  state=np.where(np.isfinite(margin),margin>0,-1).astype('i1')
  fire=ec.notification(t[rows],state==1)[1]
  z.update(tier1=margin,a1=state,notice=fire,content=score,process=ps,content_a=score>=model['content_cut'],process_a=ps>model['process_cut'])
 atomic(dest,**z)
def run(outer):
 rec=init()
 for o in outer:
  for i in [0,1,2,3]:
   k=tag(o,i);model=build(rec,o,i)
   for name,ab in [('cal',p[k+'_cal']),('train',spans(o,i,True)),('clean',spans(o,i))]:
    apply(rec,o,i,name,model,ab,not i and name=='clean')
    print(k,name,flush=True)
   gc.collect()
if __name__=='__main__':run([int(k) for k in sys.argv[1:]])

