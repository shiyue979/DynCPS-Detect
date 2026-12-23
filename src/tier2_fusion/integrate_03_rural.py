from rural import *
ARMS=['BRF30','A1','B','R','F','R_A1']
def frame(k,role,clocks=True):
 v=read(W/f'{k}-{role}-input.npz')
 if clocks:
  a=read(W/f'{k}-{role}-clock.npz');np.testing.assert_array_equal(v['row'],a['row'])
  v['F']=np.column_stack([v['wire'],a['report']])
 return v
def choose(o):
 path=M/f'{tag(o)}-inner-selection.joblib'
 if path.exists():return get_model(path)
 scores={};bank={}
 for i in range(1,4):
  k=tag(o,i);left,right=f.heads.tags(o,i);train=frame(k,'train',False);val=frame(k,'clean',False)
  r=p[right];jx=d.b.subset(val,r)
  assert not np.intersect1d(p[left],r).size
  for arm in ['B','R']:
   for c in [.0003,.003,.03]:
    head=d.b.fit_model(train,p[left],p,arm,'LR',c)
    y=d.b.predict(val,head)[jx]
    measure=d.b.metric_block(p,r,y,np.ones(len(r),bool))
    scores.setdefault((arm,c),[]).append(measure['operational_auroc'])
    bank[i,arm,c]=head
 best={arm:max([.0003,.003,.03],key=lambda c:np.mean(scores[arm,c])) for arm in ['B','R']}
 z=dict(best=best,bank=bank,scores=scores);store_model(z,path)
 print(o,best,flush=True);return z
def project(frame,heads):
 return np.column_stack([d.b.predict(frame,heads[k]) for k in ['B','R','F']]+[d.b.predict({'R':frame['A']},heads['R'])])
def score(v,bank):
 raw=project(v,bank['heads']);z=(raw-bank['center'])/bank['scale'];time=t[v['row']]
 def both(z):return np.column_stack([f.med(time,f.sumpos(z[:,[0,j,2]])) for j in [1,3]])
 off=z.copy();off[:,2]=np.nan
 return np.column_stack([both(z),z[:,0],raw[:,1],z[:,2],raw[:,3]]),both(off),raw,z
def fit(o):
 dest=M/f'{tag(o)}-heads.joblib';oof=EV/f'{tag(o)}-oof.npz'
 if dest.exists() and oof.exists():return get_model(dest),read(oof)['cuts']
 sel=choose(o);packs=[];parts=[]
 for i in range(4):
  k=tag(o,i);left,right=f.heads.tags(o,i);v=frame(k,'train');ca=frame(k,'cal');ix=d.b.subset(ca,nr(o,i,'cal'))
  heads={arm:sel['bank'][i,arm,c] if i else d.b.fit_model(v,p[left],p,arm,'LR',c) for arm,c in sel['best'].items()}
  heads['F']=d.b.fit_model(v,p[left],p,'F','LR',.003)
  for head in heads.values():
   assert not np.intersect1d(head['rows'],p[right]).size and not np.intersect1d(head['rows'],p[tag(o)+'_outer_evaluation']).size
  m,s=ec.anchor(project(ca,heads)[ix]);m[3],s[3]=m[1],s[1]
  model=dict(heads=heads,center=m,scale=s)
  y,_,raw,z=score(ca,model);my,sy=ec.anchor(y[ix]);model.update(output_center=my,output_scale=sy);packs.append(model)
  atomic(EV/f'{k}-anchor.npz',row=ca['row'],use=ix,raw=raw,z=z,y=y)
  if i==0:m0,s0=my,sy
  else:
   val=frame(k,'clean');r=p[right];jx=d.b.subset(val,r);y,_,raw,z=score(val,model)
   atomic(EV/f'{k}-validation.npz',row=val['row'],use=jx,raw=raw,z=z,y=y)
   parts.append((r,np.full(len(r),i),y[jx],(y[jx]-my)/sy*s0+m0))
 rows,inner,raw,mapped=map(np.concatenate,zip(*parts))
 normal=p['label'][rows]==0
 assert not np.intersect1d(rows,p[tag(o)+'_outer_evaluation']).size and len(set(rows))==len(rows)
 cuts=np.array([ec.thresholds(mapped[normal],rate) for rate in [.01,.05]])
 atomic(oof,row=rows,inner=inner,normal=normal,mapped=mapped,raw=raw,cuts=cuts,arms=ARMS)
 store_model(packs,dest)
 return packs,cuts
def run(o):
 bank,cuts=fit(o)
 for c in CASES:
  dest=path(o,c)
  if dest.exists():continue
  if not (W/f'{tag(o)}-{c}-clock.npz').exists():continue
  v=frame(tag(o),c);clock=read(W/f'{tag(o)}-{c}-clock.npz');r=v['row']
  y,off,raw,z=score(v,bank[0])
  def state(y):return np.where(np.isfinite(y),y>cuts[:,None,:y.shape[1]],-1).astype('i1')
  atomic(dest,**clock,raw=raw,z=z,score=y,off=off,a2=state(y),off_state=state(off),time=t[r],event=p['event'][r],eligible=d.evaluation_mask(p,o,c,r),sustained=p['sustained'][r],arms=ARMS)
  print(o,c,len(r),flush=True)
if __name__=='__main__':
 if 'select' in sys.argv:
  for o in folds:choose(o)
 else:
  for o in map(int,sys.argv[1:]):run(o)
