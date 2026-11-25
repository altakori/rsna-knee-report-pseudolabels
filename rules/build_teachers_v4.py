#!/usr/bin/env python3
from __future__ import annotations
import argparse,csv,hashlib,json,math
from pathlib import Path
TARGETS=["ACL","MCL","Medial Meniscus","Lateral Meniscus","Medial OA","Lateral OA","PF OA","Effusion","Synovitis","Baker's","Contusion","Fracture"]

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def uid(r):
 for k in ('StudyInstanceUID','study_id','StudyUID'):
  if r.get(k):return r[k].strip()
 raise ValueError('missing UID column')
def val(x):
 try:v=float(x)
 except:return None
 return v if math.isfinite(v) else None
def load(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
 out={uid(r):{t:val(r.get(t,'')) for t in TARGETS} for r in rows}
 assert len(out)==len(rows),(p,'duplicate UID')
 return out
def main():
 ap=argparse.ArgumentParser()
 for x in ['train','report','claude','sol','qwen','actual']:ap.add_argument('--'+x,type=Path,required=True)
 ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=False)
 src={x:load(getattr(a,x)) for x in ['train','report','claude','sol','qwen','actual']}
 train=src['train'];assert len(train)==4407
 gold={u for u,r in train.items() if all(r[t] in (0.0,1.0) for t in TARGETS)};assert len(gold)==58
 nongold=set(train)-gold;assert len(nongold)==4349 and set(src['qwen'])==nongold and set(src['actual'])==nongold
 for n in ['report','claude','sol']:
  assert set(src[n]).issubset(set(train)) and len(src[n])>=4406
 arms={'base_v1':['report','claude','sol'],'qwen_add':['report','claude','sol','qwen'],'actual_replace_sol':['report','claude','actual'],'combined':['report','claude','actual','qwen']}
 outputs={};rates={}
 for arm,names in arms.items():
  p=a.output/f'teacher_{arm}.csv';sums={t:0.0 for t in TARGETS}
  with p.open('w',encoding='utf-8',newline='') as f:
   w=csv.DictWriter(f,fieldnames=['StudyInstanceUID']+TARGETS,lineterminator='\n');w.writeheader()
   for u in sorted(train):
    row={'StudyInstanceUID':u}
    for t in TARGETS:
     if u in gold:y=train[u][t]
     else:
      xs=[src[n][u][t] for n in names if u in src[n] and src[n][u][t] is not None]
      assert len(xs)>=2,(arm,u,t);y=sum(xs)/len(xs);sums[t]+=y
     assert y is not None and math.isfinite(y) and 0<=y<=1
     row[t]=format(y,'.17g')
    w.writerow(row)
  outputs[p.name]=sha(p);rates[arm]={t:sums[t]/len(nongold) for t in TARGETS}
 # Formula controls on deterministic sample UIDs.
 for u in sorted(nongold)[:25]:
  for t in TARGETS:
   r=[src[n][u][t] for n in ['report','claude','sol'] if u in src[n] and src[n][u][t] is not None]
   assert len(r)>=2
 manifest={'schema_version':1,'rows':len(train),'gold_override_rows':len(gold),'non_gold_rows':len(nongold),'targets':TARGETS,'arms':arms,'source_sha256':{x:sha(getattr(a,x)) for x in ['train','report','claude','sol','qwen','actual']},'output_sha256':outputs,'non_gold_target_means':rates,'evidence_boundary':'DINO matched label-utility screen; not exact V1 ensemble reproduction'}
 (a.output/'teacher_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n',encoding='utf-8')
 print(json.dumps(manifest,sort_keys=True))
if __name__=='__main__':main()
