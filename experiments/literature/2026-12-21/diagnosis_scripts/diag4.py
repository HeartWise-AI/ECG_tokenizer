"""Descriptive: label F1 of the LLM's JSON text vs classifiers on the same ECGs and the same answer key. Aggregates only."""
import pandas as pd, numpy as np, re
from deepecg_bench import parsers
from sklearn.metrics import roc_auc_score
I='/media/data1/datasets/DeepECG-Bench/inference'; P='/media/data1/datasets/DeepECG-Bench/physionet_1.0.0'
qa=pd.read_parquet(f'{P}/qa_pairs.parquet'); qa=qa[qa.prompt_category=='json_interpretation']
KEYS=['RHYTHM','CONDUCTION','CHAMBER_ENLARGEMENT','INFARCT_ISCHEMIA','PERICARDITIS']
canon=lambda s: re.sub(r'[^a-z0-9<>=]','',s.lower())
def labs(o):
    out=set()
    if not isinstance(o,dict): return out
    for k in KEYS:
        v=o.get(k,[]); v=[v] if isinstance(v,str) else v
        if isinstance(v,list): out|={canon(str(x)) for x in v if str(x).strip()}
    return out
an=pd.read_parquet(f'{I}/generative/deepecg_tok/answers.parquet'); d=qa.merge(an,on='qa_id').drop_duplicates('ecg_id').set_index('ecg_id')
T=d.generated_answer.map(lambda t: labs(parsers.parse_json(t))); L=d.answer_text.map(lambda t: labs(parsers.parse_json(t)))
allT=pd.Series([x for s in T for x in s]).value_counts(); keep=allT[allT>=20].index
Y=pd.DataFrame({c:T.map(lambda s:c in s) for c in keep}).astype(int); YL=pd.DataFrame({c:L.map(lambda s:c in s) for c in keep}).astype(int)
def f1s(Y,Pb):
    tp=(Y&Pb).sum(); fp=((1-Y)&Pb).sum(); fn=(Y&(1-Pb)).sum(); f=2*tp/(2*tp+fp+fn).clip(lower=1)
    return f, 2*tp.sum()/(2*tp.sum()+fp.sum()+fn.sum())
res=[]; f_llm,mi=f1s(Y,YL); res.append(('DeepECG-Tok LLM, JSON text (spelling ignored)',len(keep),f_llm.mean(),mi,np.nan))
per={'llm':f_llm}
for m,name in [('deepecg_tok_probe_efficientnet','Classifier on the same frozen tokenizer (EfficientNet probe), threshold 0.5'),('deepecg_tok_probe_linear','Linear probe on the same tokenizer, threshold 0.5'),('deepecg_sl','DeepECG-SL classifier, threshold 0.5')]:
    p=pd.read_parquet(f'{I}/classifiers/{m}/predictions.parquet'); p['c']=p['head'].str.replace('dx:','',regex=False).map(canon)
    W=p.pivot_table(index='ecg_id',columns='c',values='value').reindex(Y.index)
    cols=[c for c in keep if c in W.columns]; 
    f,mi=f1s(Y[cols],(W[cols]>=0.5).astype(int)); au=np.mean([roc_auc_score(Y[c],W[c]) for c in cols if Y[c].nunique()>1])
    res.append((name,len(cols),f.mean(),mi,au)); per[m]=f
    f2,mi2=f1s(Y[cols],YL[cols]); 
    if m=='deepecg_tok_probe_efficientnet': res.append(('  (LLM JSON text on the same %d labels)'%len(cols),len(cols),f2.mean(),mi2,np.nan)); common=cols
print(pd.DataFrame(res,columns=['readout','labels','macro_F1','micro_F1','macro_AUROC']).round(3).to_string(index=False))
cmp=pd.DataFrame({'support':Y[common].sum(),'llm_f1':per['llm'][common],'probe_f1':per['deepecg_tok_probe_efficientnet'][common]}); cmp['gap']=cmp.probe_f1-cmp.llm_f1
print('\nlabels where the classifier on the same tokenizer beats the LLM text by >0.2 F1: %d of %d; LLM better by >0.05: %d'%((cmp.gap>0.2).sum(),len(cmp),(cmp.gap<-0.05).sum()))
print(cmp.sort_values('gap',ascending=False).head(15).round(2).to_string())
miss=[c for c in keep if c not in common]; print('\nJSON labels without a classifier head:',miss)
