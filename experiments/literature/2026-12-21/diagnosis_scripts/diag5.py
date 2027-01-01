"""Descriptive: how many reference answers cannot be emitted verbatim under no_repeat_ngram_size=5. Aggregates only."""
import pandas as pd, numpy as np, re, sys, collections
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained('google/medgemma-4b-it')
def rep5(ids,n=5):
    seen=set()
    for i in range(len(ids)-n+1):
        g=tuple(ids[i:i+n])
        if g in seen: return True
        seen.add(g)
    return False
def share(df,col,name):
    enc=tok(df[col].astype(str).tolist(),add_special_tokens=False)['input_ids']
    df=df.assign(rep=[rep5(x) for x in enc],ntok=[len(x) for x in enc])
    print(name); print(df.groupby('prompt_category').agg(n=('rep','size'),blocked=('rep','mean'),tok_median=('ntok','median'),tok_p95=('ntok',lambda s:s.quantile(.95)),over96=('ntok',lambda s:(s>96).mean())).round(3).to_string()); return df
P='/media/data1/datasets/DeepECG-Bench/physionet_1.0.0'
qa=pd.read_parquet(f'{P}/qa_pairs.parquet',columns=['qa_id','prompt_category','generated_answer'])
b=share(qa,'generated_answer','Benchmark answer key: share of reference answers containing a repeated 5-token sequence')
t=pd.read_parquet('/media/data1/datasets/ECG_Tokenizer/combined_test_qa_m25k_h25k.parquet',columns=['prompt_category','generated_answer','dataset'])
t=t[t.prompt_category.isin(['json_interpretation','interpretation','classification','category_infarct_ischemia','category_conduction','category_rhythm'])]
share(t,'generated_answer','\nTraining-style answer key (internal test parquet, training spelling):')
# stratified label F1 of the published model's JSON answers
sys.path.insert(0,'/volume/DeepECG-Bench/src')
from deepecg_bench import parsers
an=pd.read_parquet('/media/data1/datasets/DeepECG-Bench/inference/generative/deepecg_tok/answers.parquet')
j=b[b.prompt_category=='json_interpretation'].merge(an,on='qa_id')
KEYS=['RHYTHM','CONDUCTION','CHAMBER_ENLARGEMENT','INFARCT_ISCHEMIA','PERICARDITIS']; canon=lambda s: re.sub(r'[^a-z0-9<>=]','',s.lower())
def labs(o):
    out=set()
    if isinstance(o,dict):
        for k in KEYS:
            v=o.get(k,[]); v=[v] if isinstance(v,str) else v
            if isinstance(v,list): out|={canon(str(x)) for x in v if str(x).strip()}
    return out
for flag,g in j.groupby('rep'):
    tp=fp=fn=0
    for a,p in zip(g.generated_answer,g.answer_text):
        A=labs(parsers.parse_json(a)); B=labs(parsers.parse_json(p)); tp+=len(A&B); fp+=len(B-A); fn+=len(A-B)
    print('JSON answers whose reference %s a repeated 5-token sequence: n %d, label micro-F1 (spelling ignored) %.3f, recall %.3f, precision %.3f'%('HAS' if flag else 'has no',len(g),2*tp/(2*tp+fp+fn),tp/(tp+fn),tp/(tp+fp)))
