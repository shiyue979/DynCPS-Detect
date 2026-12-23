from core import *
import xml.etree.ElementTree as ET
from evidence import UNIT_BASE,unit_log
from numba import njit

def ratings(s):
 path=Path(os.environ.get('SHERLOCK_DATA_DIR', 'data/sherlock_v3'))/scene(s)/scene(s)/'raw/train/docs/power-grid.svg'
 tags=defaultdict(dict);ends=defaultdict(set)
 for g in ET.parse(path).iter():
  if not g.get('class','').endswith(' data-box'):continue
  k=g.get('data-element');a=[v.text.strip() for v in g.iter() if v.text and v.text.strip()]
  for i,v in enumerate(a[:-1]):
   if v=='Dest.:' and a[i+1].startswith('Bus '):ends[k].add('bus.'+a[i+1].split()[1])
   if v in ('VN [kV]:','Max I [kA]:','SN [kVA]:','Type:','Capacity [kWH]:') and a[i+1] not in ('nan','0','0.0','None'):tags[k][v]=a[i+1]
 for k in ends:
  vs=[tags[j].get('VN [kV]:') for j in ends[k]]
  if len(vs)==2 and all(vs) and len(set(vs))==1:tags[k]['VN']=vs[0]
 return {k:str(sorted(a.items())) for k,a in tags.items() if (k.startswith('line.') and len(a)==2) or (not k.startswith('line.') and a)}
def schema(s,norm):
 tags=ratings(s);groups=defaultdict(list)
 for i,(name,sem) in enumerate(zip(norm['slot_names'],norm['semantic'])):
  dev=name.split(':')[0]
  if dev in tags and np.isfinite(norm['center'][i]) and '|MEASUREMENT|' in sem and sem.split('|')[-2] in ('WATT','VAR','PER_UNIT','AMPERE','VOLT','DEGREE'):
   groups[sem+tags[dev]].append(i)
 groups={k:np.array(v) for k,v in groups.items() if len(v)>=5}
 assert groups
 for g in groups.values():assert len(set(x.split(':')[0] for x in norm['slot_names'][g]))==len(g)
 return groups
@njit(cache=True)
def loo(x):
 y=np.full_like(x,np.nan)
 for i in range(len(x)):
  a=x[i];w=np.sort(a[np.isfinite(a)]);n=len(w)
  if n<5:continue
  for j,v in enumerate(a):
   if np.isfinite(v):
    k=(n-2)//2;l=(n-1)//2
    y[i,j]=(w[k+int(v<=w[k])]+w[l+int(v<=w[l])])/2
 return y
@njit(cache=True)
def persist(x,new,epoch,stamp,t):
 y=np.full_like(x,np.nan);n=np.zeros(x.shape,np.uint8);age=np.full(x.shape,-1,np.float32);span=age.copy()
 for j in range(x.shape[1]):
  for i in range(29,len(x)):
   if not np.isfinite(x[i,j]):continue
   total=0.;count=0;last=-1;first=-1
   for u in range(i-29,i+1):
    if epoch[i,j]==epoch[u,j] and new[u,j] and np.isfinite(x[u,j]) and stamp[u,j]>last:
     total+=x[u,j];count+=1;last=stamp[u,j]
     if count==1:first=last
   n[i,j]=count
   if count:
    age[i,j]=(t[i]-last)/1e6;span[i,j]=(last-first)/1e6
    if count>=3 and t[i]-last<=29000000:y[i,j]=total/count
 return y,n,age,span
def readstate(rec,rows,ids):
 t=rec.times[rows];vs=[];ts=[];es=[];exp=[]
 for a in range(0,len(t),256):
  T=t[a:a+256,None];ob,seen=rec.applied.at(ids,T);ses,live=rec.sessions.at(rec.coas[ids],T)
  ok=seen&live&(ses['state']==1)&(ob['peer']==ses['peer'])&(ob['t']>=ses['t'])&(ob['t']>=t[0])
  old=ok&(ob['t']<T-29*US);ok &= ~old
  vs.append(np.where(ok,ob['value'],np.nan));ts.append(np.where(ok,ob['t'],-1));es.append(ses['epoch'].astype(np.int32));exp.append(old)
 return np.vstack(vs),np.vstack(ts),np.vstack(es),np.vstack(exp)
def top(x):
 w=np.abs(x);a=np.partition(np.where(np.isfinite(w),w,-np.inf),-3,axis=1)[:,-3:]
 a[~np.isfinite(a)]=np.nan
 return np.column_stack((q.summaries(a)[:,[0,2]]))
def run(s):
 q.install();p=d.load_indices(s);params=q.frozen_model(s)[0]
 norm=read(q.B_WORK/'enriched'/f'{s}-state-normal.npz');ro=read(q.WORK/f'{s}-roster.npz')
 names=norm['slot_names'];sem=norm['semantic'];units=np.array([UNIT_BASE.get(k.split('|')[-2],1.) for k in sem])
 groups=schema(s,norm);ci=np.concatenate(list(groups.values()));ri=np.array([list(names).index(k) for k in ro['names']])
 sel=np.unique(np.r_[ci,ri]);scale=norm['scale'].copy()
 for g in groups.values():scale[g]=np.maximum(scale[g],.25*np.median(scale[g]))
 print(s,len(ci),len(groups),len(names))
 raw=[];par={};evs=spans(p)
 clean=sorted({tuple(ab) for key,l in p.items() if key.endswith('_replay_spans') and '_seed' not in key for ab in l})
 longest={a:b for a,b in clean}
 todo=sys.argv[2:]
 if todo:
  df=pd.read_csv(OUT/f'{s}-schema.csv')
  for key,g in groups.items():
   subset=df[df.group==key]
   np.testing.assert_array_equal(subset.slot.values,names[g])
   par[key]=(subset.alpha.values,subset.gamma.values)
 repair=todo==['repair']
 if repair:todo=['clean']
 fast=todo==['suffix']
 if fast:todo=['clean']
 for run0 in (['test'] if todo else ['train','test']):
  rec=q.Recording(q.DATA/scene(s)/run0);rec._report_period=params['fit'][2]
  look={v['key']:i for i,v in enumerate(rec.slots)};ids=np.array([look[k] for k in names])
  for c in (['clean','loss25_101','loss25_23'] if run0=='train' else ['clean','loss25_103',*extra,*d.CASES[1:]]):
   if todo and c not in todo:continue
   work=([d.normal_span(p,k) for k in {'clean':['fit','calibration','confirmation'],'loss25_101':['fit'],'loss25_23':['confirmation']}[c]] if run0=='train' else list(longest.items()) if c in ('clean','loss25_103') else evs)
   view=rec if c in ('clean','delay05','jitter') else q.perturb_recording(rec,(0,len(rec.times)),c)
   if c in ('jitter','delay05'):
    owner=np.full(len(rec.times),-1,np.int32)
    for i,(left,right) in enumerate(evs):owner[left:right]=i
    assert np.all(owner>=0)
    view=q.play(q.Segment('S10EE',rec,owner,np.arange(len(rec.times))),c)
   if repair:work=evs
   reuse={}
   for a,b in (sorted(work,reverse=True) if fast else work):
    path=TMP/f'{s}-{run0}-{c}-{a}.npz'
    fit=run0=='train' and (a,b)==d.normal_span(p,'fit') and c=='clean'
    if repair:
     with np.load(EV/f'{s}-{c}-{a}-spatial.npz') as check:
      if len(check['row'])==b-a:continue
     print('full detail',a,b)
    if path.exists() and not fit and not repair:
     if fast:reuse[a]=b
     continue
    if todo and not fast and not repair and c=='clean' and a<14000:continue
    end=b
    src=next((l for l,r in sorted(reuse.items()) if l>a and r>=end and l+80<end),None)
    if src is not None:b=max(src+80,dict(evs).get(a,a))
    if b>src+80 if src is not None else False:b=end;src=None
    v=view
    rows=np.arange(a,b);t=rec.times[rows]
    full=c in extra or (run0=='test' and c!='loss25_103')
    choose=np.arange(len(ids)) if full else (np.sort(ri) if c in ('loss25_103','loss25_101') else sel)
    x,stamp,epoch,old=readstate(v,rows,ids[choose])
    r=np.searchsorted(choose,ri);new=stamp>t[:,None]-US
    X=np.clip((x[:,r]-ro['center'])/ro['scale'],-35,35).astype('f')
    item=dict(X=X,stamp=stamp[:,r],new=new[:,r],expired=old[:,r],row=rows,time=t)
    if full:item['Bbits']=np.packbits(np.isfinite(x),axis=1)
    if c in extra:item['B']=q.cur_coordinates(v,rows,params,norm)
    if c in ('clean','loss25_23','loss75_23') and (run0=='test' or c=='clean'):
     orig=q.asset(s,run0,(a,b),c)
     if orig.exists():np.testing.assert_allclose(X,read(orig)['X'],atol=1e-6,equal_nan=True)
    if c not in ('loss25_103','loss25_101'):
     loc=np.searchsorted(choose,ci);vals=unit_log(x[:,loc],units[ci]).astype('f')
     z=(vals-norm['center'][ci])/scale[ci];dev=[];start=0
     for key,g in groups.items():
      zz=z[:,start:start+len(g)].astype(float);start+=len(g);bg=loo(zz)
      if fit:
       aa=[];gg=[]
       for j,k in enumerate(g):
        ok=np.isfinite(bg[:,j])&(np.arange(len(t))>=209);w=bg[ok,j];y=zz[ok,j]
        var=np.var(w);gamma=np.clip(np.mean((w-w.mean())*(y-y.mean()))/var,-1.5,1.5) if var>=1e-4 else 0.
        alpha=np.mean(y-gamma*w) if len(y)>=150 else np.nan
        aa.append(alpha);gg.append(gamma)
        raw.append(dict(site=s,group=key,n=len(g),slot=names[k],support=len(y),center=norm['center'][k],scale=scale[k],var=var,alpha=alpha,gamma=gamma,sd=np.std(y),residual_sd=np.std(y-gamma*w)))
       par[key]=(np.array(aa),np.array(gg))
      alpha,gamma=par[key];dev.append(zz-alpha-gamma*bg)
     dx=np.column_stack(dev);dy,n,age,span=persist(dx,new[:,loc],epoch[:,loc],stamp[:,loc],t)
     item.update(I=top(dx),L=top(dy),local_n=np.isfinite(dx).sum(1),pers_n=np.isfinite(dy).sum(1),rawlocal=top(z),fresh_n=new[:,loc].sum(1))
     if run0=='test' and (a in {x[0] for x in evs}) and c in ('clean','loss25_23'):
      length=next(e-a for f,e in evs if f==a)
      save(EV/f'{s}-{c}-{a}-spatial.npz',slots=names[ci],row=rows[:length],n=n[:length],age=age[:length],span=span[:length],new=new[:length,loc],d=dx[:length].astype('f'),persistent=dy[:length].astype('f'))
     if fit:dump(s,{'schema':raw})
    if repair:
     old=read(path)
     for k in ['I','L','rawlocal']:np.testing.assert_allclose(old[k][:,:b-a],item[k],atol=1e-6,equal_nan=True)
     continue
    if fast:
     if src is not None:
      donor=read(TMP/f'{s}-test-clean-{src}.npz')
      for k,m in item.items():
       ax=1 if k in ('I','L','rawlocal') else 0
       prev=m.T if ax else m;ref=donor[k].T if ax else donor[k]
       np.testing.assert_allclose(prev[-20:],ref[60:80],atol=1e-6,equal_nan=True)
       arr=np.concatenate([prev,ref[80:end-src]])
       item[k]=arr.T if ax else arr
     np.testing.assert_array_equal(item['row'],np.arange(a,end))
     reuse[a]=end
     if path.exists():continue
     print('suffix',a,end,src)
    save(path,**item)
   print(s,run0,c,len(work))
if __name__=='__main__':run(sys.argv[1])
