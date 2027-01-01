"""Descriptive only: how much of the JSON label error is label spelling. Aggregates only; nothing is fitted."""
import pandas as pd, numpy as np, collections, re, json
from deepecg_bench import parsers
I='/media/data1/datasets/DeepECG-Bench/inference/generative'
P='/media/data1/datasets/DeepECG-Bench/physionet_1.0.0'
qa=pd.read_parquet(f'{P}/qa_pairs.parquet'); qa=qa[qa.prompt_category=='json_interpretation']
KEYS=['RHYTHM','CONDUCTION','CHAMBER_ENLARGEMENT','INFARCT_ISCHEMIA','PERICARDITIS']
canon=lambda s: re.sub(r'[^a-z0-9<>=]','',s.lower())
def labs(o,k,f):
    if not isinstance(o,dict): return set()
    v=o.get(k,[]); v=[v] if isinstance(v,str) else v
    return {f(str(x)) for x in v if str(x).strip()} if isinstance(v,list) else set()
def run(model,f):
    an=pd.read_parquet(f'{I}/{model}/answers.parquet',columns=['qa_id','answer_text']); d=qa.merge(an,on='qa_id')
    per={}; kk=collections.defaultdict(lambda:[0,0,0])
    for t,p in zip(d.generated_answer,d.answer_text):
        T=parsers.parse_json(t); Pd=parsers.parse_json(p)
        if T is None: continue
        for k in KEYS:
            a=labs(T,k,f); b=labs(Pd,k,f)
            for x in a&b: per.setdefault((k,x),[0,0,0])[0]+=1; kk[k][0]+=1
            for x in b-a: per.setdefault((k,x),[0,0,0])[1]+=1; kk[k][1]+=1
            for x in a-b: per.setdefault((k,x),[0,0,0])[2]+=1; kk[k][2]+=1
    pl=pd.DataFrame([(k,x,a,b,c) for (k,x),(a,b,c) in per.items()],columns=['key','label','tp','fp','fn']); pl['support']=pl.tp+pl.fn
    pl['f1']=2*pl.tp/(2*pl.tp+pl.fp+pl.fn).clip(lower=1); s=pl[pl.support>=20]
    out={'n':len(d),'micro_f1':round(2*pl.tp.sum()/(2*pl.tp.sum()+pl.fp.sum()+pl.fn.sum()),3),'macro_f1':round(s.f1.mean(),3)}
    for k in KEYS: tp,fp,fn=kk[k]; out[k]=round(2*tp/max(2*tp+fp+fn,1),3)
    return out,pl
rows=[]
for m in ['deepecg_tok']:
    for name,f in [('as scored (exact names)',parsers.normalize),('punctuation-insensitive names',canon)]:
        o,pl=run(m,f); o['model']=m; o['matching']=name; rows.append(o)
print(pd.DataFrame(rows).set_index(['model','matching']).to_string())
s=pl[pl.support>=20].copy(); s['recall']=s.tp/s.support
for a,b in [(20,100),(100,500),(500,2000),(2000,10**6)]:
    q=s[(s.support>=a)&(s.support<b)]; print('  support %5d-%-7d: %3d labels, mean recall %.2f F1 %.2f'%(a,b,len(q),q.recall.mean(),q.f1.mean()))
print(' labels never predicted:',int((s.tp+s.fp==0).sum()))
print(s.sort_values('f1').head(22)[['key','label','support','recall','f1']].round(2).to_string(index=False))
