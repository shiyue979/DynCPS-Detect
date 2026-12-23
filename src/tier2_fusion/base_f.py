from pathlib import Path
import sys,os,json,time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'EE'))
from core import *
import core,heads,physical_ee
HERE=Path(__file__).resolve().parent
from evidence import CLOCK,signed_innovation
from replay_s10 import project
OUT=HERE/'results';EV=OUT/'seconds';M=HERE/'models';TMP=HERE/'cache';FIG=HERE/'figures'
for path in (OUT,EV,M,TMP,FIG):path.mkdir(exist_ok=True,parents=True)
seeds=(11,23,37,53,71)
add=['loss75_'+str(i) for i in seeds if i!=23]
allcases=cases+add
arms=['BRF30','A1']
def file(s,o,c):return EV/f'{idx(s,o)}-{c}.npz'
def extract(s,c):
 p=d.load_indices(s);params=q.frozen_model(s)[0];model=params['model']
 norm=read(q.B_WORK/'enriched'/f'{s}-state-normal.npz')
 ro=read(q.WORK/f'{s}-roster.npz');sem=norm['semantic']
 np.testing.assert_array_equal(model.registry['slot_names'],norm['slot_names'])
 rec=q.Recording(q.DATA/scene(s)/'test');rec._report_period=params['fit'][2]
 lookup={v['key']:i for i,v in enumerate(rec.slots)}
 ids=np.array([lookup[k] for k in ro['names']])
 group=[np.ones(len(sem),bool),*(np.char.find(sem,k)>=0 for k in ("|VOLT|","|WATT|","|AMPERE|"))]
 v=q.perturb_recording(rec,(0,len(rec.times)),c)
 for a,b in spans(p):
  path=TMP/f'{s}-{c}-{a}.npz'
  if path.exists():continue
  rows=np.arange(a,b);owner=np.full(len(rec.times),-1,np.int8);owner[a:b]=0
  view=q.scoped_view(v,a,b)
  if c in extra:
   # EE stored only the maximum dual margin and seven P coordinates here.
   batch=CLOCK.receipt_batch(view,owner,rows,params['fit'],model.registry)
   z=signed_innovation(model.tree,batch)
   good=np.isfinite(z)&np.isfinite(CLOCK.persistence(batch,model.reference))
   val,sup,*_=CLOCK.aggregate(batch,abs(z),model.registry,good)
   bank=model.banks['M1'];mask=np.zeros(val.shape[1],bool);mask[[j for j,*_ in bank]]=True
   m=np.where((sup>0)&mask,CLOCK.map_tail(val,sup,bank),np.nan)
   save(path,content=q.summaries(m)[:,0])
  else:
   u=project(view,owner,rows,params,pressure=True)
   x=u['S0'];dep=(x-norm['center'])/norm['scale']
   B=np.column_stack([f for g in group if g.any() for f in (q.summaries(x[:,g]),q.summaries(dep[:,g]))]).astype('f')
   value,stamp,epoch,expired=physical_ee.readstate(v,rows,ids)
   X=np.clip((value-ro['center'])/ro['scale'],-35,35).astype('f')
   save(path,row=rows,Ref=u['Ref'],S2=u['S2'][:,:11],B=B,X=X,stamp=stamp,expired=expired,bn=np.isfinite(x).sum(1))
  print(s,c,a,b)
if __name__=='__main__':
 q.install()
 for s in ('02','01'):
  for c in ('loss75_'+sys.argv[1],'loss25_'+sys.argv[1]):extract(s,c)

