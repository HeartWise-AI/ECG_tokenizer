"""Aggregate-only diagnosis of DeepECG-Tok answers on DeepECG-Bench. Prints counts and means, never rows."""
import pandas as pd, numpy as np, re
I='/media/data1/datasets/DeepECG-Bench/inference/generative/deepecg_tok'
P='/media/data1/datasets/DeepECG-Bench/physionet_1.0.0'
qa=pd.read_parquet(f'{P}/qa_pairs.parquet'); an=pd.read_parquet(f'{I}/answers.parquet')
d=qa.merge(an,on='qa_id')
d['ref_len']=d.generated_answer.str.split().str.len(); d['ans_len']=d.answer_text.str.split().str.len()
print(d.groupby('prompt_category').agg(n=('qa_id','size'),ref_words=('ref_len','median'),ans_words=('ans_len','median'),ans_p95=('ans_len',lambda s:s.quantile(.95)),ref_p95=('ref_len',lambda s:s.quantile(.95)),exact=('qa_id',lambda s:0)).drop(columns='exact').to_string())
# LVEF: numbers
l=d[d.prompt_category=='lvef'].copy()
num=lambda s: s.str.extract(r'(\d{1,2}(?:\.\d)?)\s*%')[0].astype(float)
l['t']=num(l.generated_answer); l['p']=num(l.answer_text)
m=l.dropna(subset=['t','p'])
print('\nLVEF n',len(l),'both numeric',len(m))
print(' true mean/sd %.1f/%.1f  pred mean/sd %.1f/%.1f  bias %.2f  MAE %.2f  r %.3f'%(m.t.mean(),m.t.std(),m.p.mean(),m.p.std(),(m.p-m.t).mean(),(m.p-m.t).abs().mean(),np.corrcoef(m.t,m.p)[0,1]))
b,a=np.polyfit(m.p,m.t,1); print(' in-sample linear recalibration (descriptive only): slope %.2f intercept %.1f -> MAE %.2f'%(b,a,(a+b*m.p-m.t).abs().mean()))
print(' MAE of always predicting the mean: %.2f'%(m.t-m.t.mean()).abs().mean())
cut=lambda s: pd.cut(s,[0,30,40,50,100],labels=['<=30','31-40','41-50','>50'])
print(pd.crosstab(cut(m.t),cut(m.p),rownames=['true'],colnames=['pred'],normalize='index').round(2).to_string())
print(' distinct predicted values:',m.p.nunique(),' top5 share: %.2f'%m.p.value_counts(normalize=True).head(5).sum())
