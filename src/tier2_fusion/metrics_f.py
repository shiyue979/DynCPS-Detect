from integrate import *
from discrimination import roc
def evaluate(s):
 out=defaultdict(list);p=d.load_indices(s);inv=d.inventory(s)
 for c in allcases:
  for o in folds:
   a=read(file(s,o,c));t=a['time'];r=a['row'];ok=a['eligible'];pos,neg=d.b.masks(p,r,ok);a1=a['a1'];win=event_masks(p,o,a,inv)
   tag=dict(site=s,case=c,fold=o);use=pos|neg
   report_events(out,tag|dict(mode='native',arm='Tier1',budget=0),win,t,a['tier1'],a1,a1,neg)
   out['burden'].append(tag|dict(normal=neg.sum(),seconds=ok.sum(),notifications=(a['notice']&ok).sum(),normal_notices=(a['notice']&neg).sum(),hour=3600*(a['notice']&neg).sum()/neg.sum(),m1=a['clock_q'][ok,0].mean(),p2=a['clock_q'][ok,1].mean(),q=(a1[ok]>=0).mean(),active=(a1[neg]==1).mean(),F=a['qualified'][ok,2].mean()))
   modes=[('receiver','score','a2')]
   if 'off' in a:modes.extend([('outage','off','off_state'),('control','off','control_state')])
   both=np.isfinite(a['score']).all(1)
   if 'off' in a:both&=np.isfinite(a['off']).all(1)
   for mode,col,st in modes:
    for j,k in enumerate(arms):
     x=a[col][:,j];states=a[st][:,:,j];h=tag|dict(mode=mode,arm=k)
     rec=d.b.metric_block(p,r,x,ok)
     share=cohort(pos&both,neg&both,x)
     out['scores'].append(h|rec|dict(common_auc=share['op_auc'],common_ap=share['op_ap'],common_pos=share['pos'],common_neg=share['neg']))
     curves={};roc(h|dict(pool='fold'),pos[use],x[use],out,curves)
     if mode!='control':
      out['roc'].extend([h|dict(fpr=fp,tpr=tp) for _,_,_,fp,tp in list(curves.values())[1]])
     th=out['oracle'][-3]['threshold_ge']
     for typ in d.b.KINDS:
      m=pos&np.isin(a['event'],[int(v['code']) for v in inv if v['class_name']==typ])
      if m.any():out['family'].append(h|dict(kind=typ,oracle1=(m&(x>=th)).sum(),strict=(m&(states[0]==1)).sum(),reference=(m&(states[1]==1)).sum())|cohort(m,neg,x))
     for l,budget in enumerate((1,5)):
      state=states[l];u=h|dict(budget=budget)
      compare(out,u,t,x,a1,state,ok,pos,neg)
      n,long=runs(t,neg&(state==1))
      out['points'][-1].update(episodes=n,longest=long,seconds_per_run=div(out['points'][-1]['fp'],n))
      report_events(out,u,win,t,x,state,a1,neg)
      for row,(ev,w,m,*_) in zip(out['events'][-len(win):],win):
       hit=t[w&(state==1)];late=t[m&(state==1)]
       row.update(first2=(hit[0]-ev['start'])/US if len(hit) else None,first_sustained=(late[0]-ev['start'])/US if len(late) else None,oracle1=(m&(x>=th)).sum())
  print(s,c)
 for k,v in out.items():pd.DataFrame(v).to_csv(OUT/(f'{s}-{k}.csv'+('.gz' if k=='roc' else '')),index=False)
if __name__=='__main__':evaluate(sys.argv[1])
