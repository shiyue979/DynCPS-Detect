from core import *
from functools import lru_cache
from time import sleep
@lru_cache(None)
def part(s,run,c,a):
 file=TMP/f'{s}-{run}-{c}-{a}-project.npz'
 for _ in range(1800):
  if file.exists():break
  sleep(1)
 sleep(.01)
 data=read(file)
 for k in ('I','L','rawlocal'):
  if k in data:
   assert data[k].shape==(2,len(data['row']))
   data[k]=data[k].T.copy()
 return data
def frame(s,p,key,c='clean',augment=False):
 cal=key=='calibration';run='train' if cal else 'test'
 seg=[d.normal_span(p,key)] if cal else p[key+'_replay_spans']
 chunks=[]
 for a,b in seg:
  f=part(s,run,c,a);item={k:v[:b-a] for k,v in f.items()}
  np.testing.assert_array_equal(item['row'],np.arange(a,b))
  if c in extra:
   z=read(TMP/f'{s}-{c}-{a}-tier.npz')
   item['Ref']=z['Ref'];item['F-core']=np.column_stack((d.frame(s,run,(a,b))['F-core'][:,:6],z['report']))
   item['Ridge']=item['A0']
  else:
   base=d.frame(s,run,(a,b),c)
   np.testing.assert_allclose(item['A0'],base['Ridge'],atol=2e-5,rtol=2e-6,equal_nan=True)
   item.update({k:base[k] for k in ('Ref','B','F-core','Ridge')})
  if augment:
   z=part(s,run,'loss25_103',a)
   for k in ['A1','A0']:item[k+'aug']=z[k][:b-a]
  chunks.append(item)
 return {k:np.concatenate([f[k] for f in chunks]) for k in chunks[0]}
def fitlr(x,rows,p,extra_x=None,meta=False):
 y=p['sustained'][rows].astype(int);w=d.b.weights(y,p['event'][rows]);n=len(rows)
 if extra_x is not None:
  x=np.vstack((x,extra_x));w=np.tile(w/2,2);y=np.tile(y,2)
 sc=None
 if not meta:
  sc=d.b.TrainScale().fit(x);sc.missing_columns[:]=False;X=sc.transform(x)
 else:X=np.nan_to_num(x)
 lr=d.b.LogisticRegression(C=.003,solver='lbfgs',max_iter=350,random_state=42)
 lr.fit(X,y,sample_weight=w)
 assert lr.n_iter_[0]<350 and np.isclose(w.sum(),n)
 return dict(model=lr,scale=sc,rows=rows,train_sha256=d.b.row_hash(rows),weight=w)
def predict(m,x):
 sc=m['scale'];v=sc.transform(x) if sc is not None else np.nan_to_num(x)
 return np.where(np.isfinite(x).any(1),m['model'].decision_function(v),np.nan)
def trainrows(p,key):
 r=p[key];return r[(p['label'][r]==0)|p['sustained'][r]]
def tags(o,i=0):
 pref=f'o{o:02d}';sub=pref+f'_i{i:02d}'
 return (sub+'_inner_train',sub+'_inner_validation') if i else (pref+'_outer_refit',pref+'_outer_evaluation')
def make(s,p,o,i,bk,cal,out):
 key,val=tags(o,i);r=trainrows(p,key)
 f=frame(s,p,key,augment=True);ix=d.b.subset(f,r)
 assert not np.intersect1d(r,p[val]).size
 models=bk['models'][i];np.testing.assert_array_equal(r,models[1]['rows'])
 heads={'B':(models[0],'B'),'R':(models[1],'Ridge'),'F':(models[3],'F-core'),'A1':(models[1],'A1')}
 for tag,col in [('A2','A2'),('A3','A1'),('A4','A1'),('A5','A0'),('A0fix','A0'),('I','I'),('L','L')]:
  m=fitlr(f[col][ix],r,p,f[col+'aug'][ix] if tag in ('A4','A5') else None)
  heads[tag]=(m,col)
  out['training'].append(dict(site=s,fold=o,inner=i,key=key,arm=tag,n=len(r),pos=p['sustained'][r].sum(),sha=m['train_sha256'],iterations=m['model'].n_iter_[0],norm=np.linalg.norm(m['model'].coef_),aug=tag in ('A4','A5')))
 heads['Gate']=(heads['A3'][0],'G')
 raw=project(cal,heads);m,v=ec.anchor(raw[209:])
 for j,h in enumerate(heads):
  if h=='A1':m[j],v[j]=bk['calibration'][i][2][1],bk['calibration'][i][3][1]
  out['anchors'].append(dict(site=s,fold=o,inner=i,head=h,center=m[j],scale=v[j]))
 return heads,m,v
def project(f,heads):return np.column_stack([predict(h,f[col]) for h,col in heads.values()])
def score(f,pack):
 heads,m,v=pack;raw=project(f,heads);z=(raw-m)/v
 t=f['time'];y=dict(zip(heads,z.T));rawmap=dict(zip(heads,raw.T))
 result={'BRF30':med(t,sumpos(z[:,:3])),'B':y['B'],'F':y['F'],'R':rawmap['R']}
 for k in ('A1','A2','A3','Gate','A4','A5','A0fix'):
  result['R_'+k]=rawmap[k]
  result[k]=med(t,sumpos(np.column_stack((y['B'],y[k],y['F']))))
 for k in ('I','L'):
  result[k]=rawmap[k]
  result['B'+k]=d.fixed(np.column_stack((y['B'],y[k])),'positive')
  result['BRF'+k+'30']=med(t,d.fixed(np.column_stack((z[:,:3],y[k])),'positive'))
 return np.column_stack(list(result.values())),list(result),raw,z
def calibrate(s,p,o,out):
 bk=mod(s,o);cp=readcase(s,o,'oof');cal=frame(s,p,'calibration');bank=[]
 for i in range(4):
  pack=make(s,p,o,i,bk,cal,out);bank.append(pack)
  ca,arms,_,_=score(cal,pack);m,v=ec.anchor(ca[209:])
  if i==0:
   m0,v0=m,v;raw=np.full((len(cp['row']),len(arms)),np.nan);mapped=raw.copy()
  else:
   key,val=tags(o,i);f=frame(s,p,val);use=cp['inner']==i;ix=d.b.subset(f,p[val]);np.testing.assert_array_equal(cp['row'][use],p[val])
   y,_,br,z=score(f,pack)
   np.testing.assert_allclose(z[ix,:3],cp['z'][use][:,[0,1,3]],atol=1e-8,equal_nan=True)
   raw[use]=y[ix];mapped[use]=(y[ix]-m)/v*v0+m0
   save(EV/f'{idx(s,o)}-inner{i}.npz',row=f['row'],time=f['time'],heads=np.array(list(pack[0])),raw=br,z=z,valid_rows=p[val],center=m,scale=v)
 cuts=np.array([ec.thresholds(mapped[cp['normal']],rate) for rate in (.01,.05)])
 np.testing.assert_allclose(cuts[:,0],cp['cuts'][:,list(cp['arms']).index('BRF30')],atol=1e-8)
 for j,k in enumerate(arms):out['cuts'].append(dict(site=s,fold=o,arm=k,strict=cuts[0,j],reference=cuts[1,j],n=cp['normal'].sum(),sha=d.b.row_hash(cp['row'][cp['normal']])))
 save(EV/f'{idx(s,o)}-oof.npz',row=cp['row'],inner=cp['inner'],normal=cp['normal'],raw=raw,mapped=mapped,arms=np.array(arms),cuts=cuts,center=m0,scale=v0)
 joblib.dump(bank,EV/f'{idx(s,o)}-heads.joblib',compress=3)
 return bank[0],cuts
def run(s):
 p=d.load_indices(s);out=defaultdict(list)
 models={o:calibrate(s,p,o,out) for o in folds};dump(s,out)
 print(s,'fit done')
 for c in ['clean',*extra,*d.CASES[1:]]:
  for o in folds:
   pack,ct=models[o];f=frame(s,p,tags(o)[1],c)
   y,arms,raw,z=score(f,pack);r=f['row'];t=f['time']
   a1,notice,a2,_=ec.dual(t,f['Ref'],y,ct)
   if c not in extra:
    old=readcase(s,o,c)
    np.testing.assert_allclose(y[:,0],old['score'][:,list(old['arms']).index('BRF30')],atol=1e-8,equal_nan=True)
    np.testing.assert_array_equal(notice,old['notice'])
   save(EV/f'{idx(s,o)}-{c}-pred.npz',row=r,time=t,tier1=f['Ref'],a1=a1,notice=notice,a2=a2,eligible=d.evaluation_mask(p,o,c,r),event=p['event'][r],sustained=p['sustained'][r],label=p['label'][r],raw=raw,z=z,heads=np.array(list(pack[0])),score=y,arms=np.array(arms),cuts=ct,B=f['B'],Ridge=f['Ridge'],F=f['F-core'],local_n=f['local_n'],pers_n=f['pers_n'],fresh_n=f['fresh_n'])
  print(s,c)
if __name__=='__main__':run(sys.argv[1])
