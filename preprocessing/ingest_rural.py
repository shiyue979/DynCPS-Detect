from pathlib import Path
import sys,shutil,zipfile,hashlib,numpy as np,json
V=Path(__file__).resolve().parent;P=V.parent;scene='03-Rural';root=V/'work'/scene/'test';root.mkdir(parents=True,exist_ok=True)
sys.path[:0]=list(map(str,[P/'DynCPS-Detect',P/'HOW-S10/B']))
import reconstruct as r
src=r.load(P/'TRANSFER-01/results/03_Static_Inputs.json');path=Path(src['archive'])
def main():
 m,h,old,parser=r.assets();r.SCENES[scene]='n402'
 # No switch-pair detector in RC1. Do not import any Semiurban relation.
 r.relation_roster=lambda *args:[]
 m['acceptance']['archive_lineage']=[dict(path=str(path),scene=scene)]
 meta=dict(source=src)
 with path.open('rb') as f:assert hashlib.file_digest(f,'md5').hexdigest()==src['md5']
 meta['sha256']=r.hash_file(path)
 with zipfile.ZipFile(path) as z:
  assert not any('/train/' in n or '/train.' in n for n in z.namelist())
  meta['members']={v.filename:[v.file_size,v.CRC] for v in z.infolist()}
  r.write_json(V/'results/Official.json',meta)
  (V/'results/events.json').write_bytes(z.read('03-Rural/ipal/test/events.json'))
  raw=V/'work/mirror.pcap'
  with z.open('03-Rural/raw/test/pcap/switch-n402-pcap-mir2.pcap') as inp,raw.open('wb') as out:shutil.copyfileobj(inp,out)
 r.rebuild(scene,'test',root,300,m,h,old,parser)
 import communication_b as cb
 t=np.load(root/'decisions_us.npy');a=r.load(root/'recording.json')
 res=cb.scan(raw,t,r.load(root/'channel_registry.json'),next(b for k,b in a['source_members'].items() if k.endswith('.pcap')))
 np.savez_compressed(V/'work/wire.npz',time=t,count=res[0],visible=res[1],exchanges=res[2],names=cb.NAMES)
 r.write_json(V/'results/Wire.json',res[3])
 print('done')
if __name__=='__main__':main()
