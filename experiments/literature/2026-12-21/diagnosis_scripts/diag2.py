"""Aggregate-only diagnosis, part 2: JSON label sets, AFib / SHD / ACO answer distributions. Prints aggregates only."""
import pandas as pd, numpy as np, collections
from deepecg_bench import parsers
I='/media/data1/datasets/DeepECG-Bench/inference/generative/deepecg_tok'
P='/media/data1/datasets/DeepECG-Bench/physionet_1.0.0'
qa=pd.read_parquet(f'{P}/qa_pairs.parquet'); an=pd.read_parquet(f'{I}/answers.parquet')
d=qa.merge(an,on='qa_id')
KEYS=['RHYTHM','CONDUCTION','CHAMBER_ENLARGEMENT','INFARCT_ISCHEMIA','PERICARDITIS']
def labs(o,k):
    if not isinstance(o,dict): return None
    v=o.get(k,[]) 
    if isinstance(v,str): v=[v]
    if not isinstance(v,list): return set()
    return {parsers.normalize(str(x)) for x in v if str(x).strip()}
j=d[d.prompt_category=='json_interpretation']
tp=collections.Counter(); fp=collections.Counter(); fn=collections.Counter(); nt=[]; npred=[]; exact=0; n=0; unp=0
per={}
for t,p in zip(j.generated_answer,j.answer_text):
    T=parsers.parse_json(t); Pd=parsers.parse_json(p)
    if T is None: continue
    n+=1
    if Pd is None: unp+=1
    st=set(); sp=set()
    for k in KEYS:
        a=labs(T,k) or set(); b=(labs(Pd,k) or set()) if Pd is not None else set()
        for x in a&b: tp[k]+=1; per.setdefault((k,x),[0,0,0])[0]+=1
        for x in b-a: fp[k]+=1; per.setdefault((k,x),[0,0,0])[1]+=1
        for x in a-b: fn[k]+=1; per.setdefault((k,x),[0,0,0])[2]+=1
        st|={(k,x) for x in a}; sp|={(k,x) for x in b}
    nt.append(len(st)); npred.append(len(sp)); exact+=(st==sp)
nt=np.array(nt); npred=np.array(npred)
print('JSON n',n,'unparsed',unp,'exact label-set match %.3f'%(exact/n))
print(' labels per ECG: reference mean %.2f, predicted mean %.2f; reference with 0 labels %.2f, predicted with 0 labels %.2f'%(nt.mean(),npred.mean(),(nt==0).mean(),(npred==0).mean()))
for k in KEYS:
    pr=tp[k]/max(tp[k]+fp[k],1); rc=tp[k]/max(tp[k]+fn[k],1); print(' %-20s support %6d precision %.2f recall %.2f'%(k,tp[k]+fn[k],pr,rc))
for lo,hi in [(0,0),(1,1),(2,2),(3,4),(5,99)]:
    m=(nt>=lo)&(nt<=hi)
    print(' reference labels %d-%d: n %5d, predicted mean %.2f'%(lo,hi,m.sum(),npred[m].mean()))
pl=pd.DataFrame([(k,x,a,b,c) for (k,x),(a,b,c) in per.items()],columns=['key','label','tp','fp','fn'])
pl['support']=pl.tp+pl.fn; pl['recall']=pl.tp/pl.support.clip(lower=1); pl['precision']=pl.tp/(pl.tp+pl.fp).clip(lower=1); pl['f1']=2*pl.tp/(2*pl.tp+pl.fp+pl.fn).clip(lower=1)
s=pl[pl.support>=20]
print(' distinct labels with support>=20:',len(s),' macro-F1 %.3f  micro-F1 %.3f'%(s.f1.mean(),2*pl.tp.sum()/(2*pl.tp.sum()+pl.fp.sum()+pl.fn.sum())))
for a,b in [(20,100),(100,500),(500,2000),(2000,10**6)]:
    q=s[(s.support>=a)&(s.support<b)]; print('  support %5d-%-7d: %3d labels, mean recall %.2f precision %.2f F1 %.2f'%(a,b,len(q),q.recall.mean(),q.precision.mean(),q.f1.mean()))
print(' labels never predicted (support>=20):',int((s.tp+s.fp==0).sum()),'; predicted labels not in any reference:',int((pl.support==0).sum()),'accounting for',int(pl[pl.support==0].fp.sum()),'false positives of',int(pl.fp.sum()))
# AFib risk
a=d[d.prompt_category=='afib_risk']; t=a.generated_answer.map(parsers.afib_risk_level); p=a.answer_text.map(parsers.afib_risk_level)
print('\nAFib risk level (0 low,1 moderate,2 high): reference dist',t.value_counts(normalize=True).round(2).to_dict(),'predicted dist',p.value_counts(normalize=True,dropna=False).round(2).to_dict())
print(pd.crosstab(t,p,rownames=['ref'],colnames=['pred'],normalize='index').round(2).to_string())
lab=pd.read_csv(f'{P}/labels.csv',usecols=['ecg_id','echonext_shd_binary','acs_condition_is_acute','afib_label_5y'])
s=d[d.prompt_category=='structural_heart_disease'].merge(lab,on='ecg_id'); yp=s.answer_text.map(parsers.yes_no); print('\nSHD prevalence %.2f, predicted yes rate %.2f, unparsed %.3f'%(s.echonext_shd_binary.mean(),yp.mean(),yp.isna().mean()))
c=d[d.prompt_category=='acs_severity'].merge(lab,on='ecg_id'); print('ACO labelled n',c.acs_condition_is_acute.notna().sum(),'positives',int(c.acs_condition_is_acute.sum()))
print('\nTop predicted label strings absent from every reference (aggregate counts):')
print(pl[pl.support==0].sort_values('fp',ascending=False).head(18)[['key','label','fp']].to_string(index=False))
print('\nReference INFARCT_ISCHEMIA labels by support with recall:')
print(pl[(pl.key=='INFARCT_ISCHEMIA')&(pl.support>0)].sort_values('support',ascending=False).head(14)[['label','support','recall','precision']].round(2).to_string(index=False))
print('\nWorst frequent labels (support>=500) by F1:')
print(pl[pl.support>=500].sort_values('f1').head(14)[['key','label','support','recall','precision','f1']].round(2).to_string(index=False))
