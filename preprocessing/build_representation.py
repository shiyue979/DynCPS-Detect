import argparse,csv,gzip,hashlib,json,math,os,pathlib,re,zipfile
from collections import Counter,defaultdict
from jsonschema import Draft202012Validator
OUT=pathlib.Path(__file__).resolve().parent
BASE=pathlib.Path(os.environ.get('SHERLOCK_WORKSPACE_DIR', 'data'))
AUD=BASE/'EXP-00A_Audit_v3'
OLD=pathlib.Path(os.environ.get('LEGACY_PREPROC_DIR', 'preprocessing'))
SCENES=['01-Basic','02-Semiurban','03-Rural']
PHYS={'bus':'bus','line':'line','trafo':'transformer','load':'load','sgen':'static_generator','gen':'generator','storage':'storage','switch':'electrical_switch','external_grid':'external_grid'}
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(name,rr):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in rr for k in r)));w.writeheader();w.writerows(rr)
def nodekind(label):
    for pat,t in [(r'^RTU\b','rtu'),(r'^MTU\b','mtu'),(r'\bIED\b','ied'),(r'router','router'),(r'switch|sw-edge|sw-it|sw-server|sw-external|sw-management','network_switch'),(r'server','server')]:
        if re.search(pat,label,re.I):return t
    return 'network_node_unclassified'
def uid(scene,kind,raw):return f'{scene}/{kind}/{raw}'
def endpoint(a):
    return next((x for x in ['from','to','hv','lv','mv'] if a.endswith('_'+x)), 'device')
def convert(raw,scene,run,fields,devices,relations,source,row0=0):
    """Convert one IPAL snapshot or a static schema. Never passes through labels."""
    selected=[r for r in fields if r['run']==run and r['status']=='mapped']
    index=defaultdict(list)
    for r in selected:index[r['raw_field']].append(r)
    samples=[]
    for key, mappings in sorted(index.items()):
        ch=mappings[0]
        same=len({m['semantic_id'] for m in mappings})==1 and len({m['device_id'] for m in mappings})==1
        if not same:continue
        v=raw['state'].get(key) if raw else None
        if not isinstance(v,(bool,int,float)) or isinstance(v,float) and not math.isfinite(v):v=None
        samples.append(dict(channel_id=uid(scene,'state',key),device_id=ch['device_id'],semantic_id=ch['semantic_id'],
            raw_field=key,ioa_candidates=sorted({m['ioa'] for m in mappings}),value=v,
            state='schema_only' if raw is None else 'snapshot_value' if v is not None else 'no_observation',
            observation_source='none' if raw is None else 'ipal_cache',
            receive_time=None,source_time=None,update=None,quality=None,session_id=None))
    return dict(schema_version='1.0-candidate',scene=scene,run=run,time_s=raw['timestamp'] if raw else None,
        row0=row0 if raw else None,source=source,devices=devices,channels=samples,relations=relations)
def build(base,aud,old):
    audited=read(aud/'audit_manifest.json')
    assert audited['version']=='Sherlock v3'
    refs={x['path']:x['sha256'] for x in audited['files']}
    names=['field_semantic_mapping.csv','topology_device_mapping.csv','cross_scene_field_semantics.csv','cross_scene_ioa_overlap.csv','temporal_quality_audit.csv','event_isolation_index.csv','conflict_and_missingness_log.md','EXP00A_Dataset_Audit_Report.md']
    for n in names:assert sha(aud/n)==refs[n],n
    field_src=rows(aud/names[0]);top=rows(aud/names[1])
    dev={}; links={}; feats=[]; sem={}; rel=[]; read_refs=[]
    amap={x['dataset']:x for x in audited['archives']}
    def device(scene,domain,raw,t,src,run,label=''):
        k=uid(scene,domain,raw)
        r=dev.setdefault(k,dict(scene=scene,id=k,domain=domain,local_id=raw,type=t,label=label,sources=set(),runs=set()))
        r['sources'].add(src);r['runs'].add(run)
        return k
    for r in top:
        run=r['run'];sc=run.split('/')[0];raw=r['id'];src=r['source']
        if r['kind']=='element' and src.endswith('/network.svg'):
            device(sc,'communication',raw,nodekind(r['related']),src,run,r['related'])
        elif r['kind']=='element' and src.endswith('/power-grid.svg'):
            family=raw.split('.')[0]
            if family in PHYS:device(sc,'physical',raw,PHYS[family],src,run)
        elif r['kind']=='data_point':
            el=r['related'];fa=el.split('.')[0]
            if el and fa in PHYS:
                p=device(sc,'physical',el,PHYS[fa],src,run)
                links[(run,raw)]=(p,r['candidate_network_node'],r['candidate_node_source'])
    for r in field_src:
        if r['layer']!='IPAL state':continue
        run=r['run'];sc=run.split('/')[0];io=r['ioa'];attr=r['attribute'];key=r['field']
        if sc=='03-Rural' and not io:continue
        if sc!='03-Rural' and not io and not r['type']:continue
        expected=links.get((run,io))
        status='mapped' if expected and attr and r['context'] and r['unit'] and r['scale'] else 'unresolved_metadata'
        typ=dev[expected[0]]['type'] if expected else ''
        side=endpoint(attr)
        sig=(typ,attr,side,r['context'],r['unit'],r['scale'])
        sid='|'.join(sig) if status=='mapped' else ''
        if sid:
            v=sem.setdefault(sid,dict(semantic_id=sid,device_type=typ,quantity=attr,terminal=side,context=r['context'],unit=r['unit'],scale=r['scale'],meaning=r['description'],scenes=set(),types=set()))
            v['scenes'].add(sc)
            if sc!='03-Rural' and r['type']:v['types'].add(r['type'])
        feats.append(dict(scene=sc,run=run,raw_field=key,ioa=io,device_id=expected[0] if expected else '',semantic_id=sid,
            status=status,reason='' if sid else 'test-only constant, unknown semantics' if key=='test' else 'unresolved owner, unit, context or scale',
            dtype='' if sc=='03-Rural' else r['type'],inventory='static_rule' if sc=='03-Rural' else 'observed_state' if r['type'] else 'rule_only',
            candidate_node=uid(sc,'communication',expected[1]) if expected and expected[1] else '',
            source=r['mapping_source'] if io else r['source'],rule_source=r['rule_source']))
    def relation(sc,run,id,family,endpoints,inputs,source,status,conditions='',direction=''):
        rel.append(dict(scene=sc,run=run,id=uid(sc,'relation',id),family=family,endpoints=endpoints,inputs=inputs,source=str(source),
            status=status,conditions=conditions,direction=direction))
    seen=set()
    for r in top:
        if r['kind']!='network_edge' or not r['source'].endswith('/network.svg'):continue
        run=r['run'];sc=run.split('/')[0];a,b=sorted([r['id'],r['related']]);k=(run,a,b)
        if k in seen:continue
        seen.add(k);ends=[device(sc,'communication',n,'network_node_unclassified',r['source'],run) for n in (a,b)]
        relation(sc,run,f'{run}/{a}/{b}','communication_link',ends,[],r['source'],'static_confirmed','Live session state separate','undirected')
    for (run,io),(p,n,src) in links.items():
        sc=run.split('/')[0];node=uid(sc,'communication',n)
        if n and node in dev:
            relation(sc,run,f'{run}/ownership/{io}','point_to_communication_node',[p,node],[dict(ioa=io)],src,'candidate_numeric_only','Requires wire or independently verified station binding')
    histories=[('01-Basic/test','relation_observability_v1/relation_register_final.json',None),
      ('02-Semiurban/train','semiurban_confirmation_v1/threshold_lock.json','roster_train'),
      ('02-Semiurban/train','semiurban_normal_relations_v1/protocol_lock.json','transformer_roster')]
    for run,name,key in histories:
        p=old/name;data=read(p);sc=run.split('/')[0];read_refs.append(p)
        for item in (data[key] if key else data):
            inp=item.get('inputs',[]); bound=[]
            for x in inp:
                io=str(x.get('address',''))
                m=next((f for f in feats if f['run']==run and f['ioa']==io and f['status']=='mapped'),None) if io else None
                bound.append(dict(historical=x,ioa=io,device_id=m['device_id'] if m else None,semantic_id=m['semantic_id'] if m else None))
            ends=sorted({b['device_id'] for b in bound if b['device_id']})
            relation(sc,run,f"{run}/history/{item['id']}",item.get('family') or ('transformer_terminal_voltage' if 'transformer' in name or key=='transformer_roster' else 'line_terminal_voltage'),ends,bound,p,
                 'historical_inputs_mapped' if bound and all(x['device_id'] for x in bound) else 'historical_partial',
                 str(item.get('applicability','Wiring, endpoint voltage base, switch state and reception pairing must hold')),
                 str(item.get('formula','Historical ordered inputs; no residual recomputed')))
    devrows=[dict(r,sources=sorted(r['sources']),runs=sorted(r['runs'])) for r in dev.values()]
    def flat(r):return {k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict,set)) and not isinstance(v,set) else '|'.join(sorted(v)) if isinstance(v,set) else v for k,v in r.items()}
    table('scenario_device_mapping.csv',[flat(r) for r in devrows])
    table('scenario_feature_mapping.csv',feats)
    table('measurement_semantic_dictionary.csv',[flat(r) for r in sem.values()])
    table('relation_registry.csv',[flat(r) for r in rel])
    types=sorted({r['type'] for r in devrows}|{'ied'})
    table('device_type_registry.csv',[dict(type=t,**{s:sum(r['scene']==s and r['type']==t for r in devrows) for s in SCENES}) for t in types])
    common=set.intersection(*[{r['semantic_id'] for r in feats if r['scene']==s and r['semantic_id']} for s in SCENES])
    comp=[]
    for run in sorted({r['run'] for r in feats}):
        sc=run.split('/')[0];ff=[r for r in feats if r['run']==run and r['inventory']!='rule_only'];kk={r['raw_field'] for r in ff};good={r['raw_field'] for r in ff if r['semantic_id']};dr=[r for r in devrows if run in r['runs']]
        signs={r['semantic_id'] for r in ff if r['semantic_id']}
        comp.append(dict(scene=sc,run=run,basis='static rule keys' if sc=='03-Rural' else 'observed audit state keys',
            physical=sum(r['domain']=='physical' for r in dr),communication=sum(r['domain']=='communication' for r in dr),device_types=Counter(r['type'] for r in dr),
            keys=len(kk),mapped=len(good),ratio=len(good)/len(kk),unmapped=sorted(kk-good),signatures=len(signs),
            shared_signature_count=len(signs&common),scene_only=sorted(signs-{r['semantic_id'] for r in feats if r['scene']!=sc}),
            relation_types=Counter(r['family'] for r in rel if r['run']==run)))
    table('cross_scenario_compatibility.csv',[flat(r) for r in comp])
    out=OUT/'representation_examples';out.mkdir(exist_ok=True)
    for sc in SCENES:
        split='test' if sc=='03-Rural' else 'train';run=f'{sc}/{split}'
        dr=[r for r in devrows if run in r['runs']]
        rr=[{k:v for k,v in r.items() if k in ['id','family','endpoints','source','status']} for r in rel if r['run']==run and r['family']=='communication_link']
        raw=None;source=str(aud/names[0])
        if split=='train':
            zpath=base/(sc+'.zip')
            assert zpath.stat().st_size==amap[sc]['bytes']
            with zipfile.ZipFile(zpath) as z:
                initial=next(n for n in z.namelist() if n.startswith(f'{sc}/train.') and n.endswith('.state.gz'))
                with gzip.GzipFile(fileobj=z.open(initial)) as g:raw=json.loads(g.readline())
            source=str(zpath)+'!/'+initial
        example=convert(raw,sc,run,feats,dr,rr,source)
        # Small examples keep deterministic device coverage and a valid induced communication subgraph.
        chosen={r['device_id'] for r in example['channels'][:12]}
        if rr:chosen.update(rr[0]['endpoints'])
        example['devices']=[r for r in dr if r['id'] in chosen]
        example['channels']=[r for r in example['channels'] if r['device_id'] in chosen][:24]
        example['relations']=[r for r in rr if set(r['endpoints'])<=chosen][:4]
        write(out/(sc+'.json'),example)
    write(OUT/'build_evidence.json',dict(audit_manifest=str(aud/'audit_manifest.json'),audit_manifest_sha256=sha(aud/'audit_manifest.json'),
        archives=audited['archives'],verified_metadata={n:refs[n] for n in names},relation_sources={str(p):sha(p) for p in read_refs},
        rural='Static rule/IOA and SVG rows only; no Rural archive, state values, events, targets or outcome tables read for construction. Audit references with events were hash checked only.'))
def check():
    schema=read(OUT/'representation_schema.json')
    Draft202012Validator.check_schema(schema)
    validator=Draft202012Validator(schema)
    mapped=rows(OUT/'scenario_feature_mapping.csv')
    devices=rows(OUT/'scenario_device_mapping.csv')
    dictionary={r['semantic_id'] for r in rows(OUT/'measurement_semantic_dictionary.csv')}
    ids={r['id'] for r in devices}
    assert len(ids)==len(devices)
    assert all(r['device_id'] in ids and r['semantic_id'] in dictionary for r in mapped if r['status']=='mapped')
    assert all(set(json.loads(r['endpoints']))<=ids for r in rows(OUT/'relation_registry.csv'))
    for s in SCENES:
        v=read(OUT/'representation_examples'/(s+'.json'));validator.validate(v)
        assert v['scene']==s
        local={d['id'] for d in v['devices']}
        assert all(x.startswith(s+'/') for x in local)
        assert len({c['channel_id'] for c in v['channels']})==len(v['channels'])
        assert all(c['device_id'] in local and c['semantic_id'] in dictionary for c in v['channels'])
        assert all(set(r['endpoints'])<=local for r in v['relations'])
        assert all(c['receive_time'] is None and c['update'] is None for c in v['channels'])
        if s=='03-Rural':assert v['time_s'] is None and all(c['value'] is None and c['state']=='schema_only' for c in v['channels'])
        else:assert any(c['value'] is not None for c in v['channels'])
    assert any(r['raw_field']=='test' and r['run']=='02-Semiurban/test' and r['status']!='mapped' for r in mapped)
    print('PASS: three schema examples, full mapping and relation references, protected Rural, quarantined test key')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=pathlib.Path,default=BASE/'sherlock v3')
    p.add_argument('--audit',type=pathlib.Path,default=AUD);p.add_argument('--history',type=pathlib.Path,default=OLD)
    p.add_argument('--check',action='store_true');a=p.parse_args()
    if not a.check:build(a.base,a.audit,a.history)
    check()

