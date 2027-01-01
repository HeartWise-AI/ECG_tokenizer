"""Descriptive: on a sample of TRAINING ECGs, compare current training answers with the benchmark generator's
answers for the same ECG and question type. Aggregates only."""
import pyarrow.parquet as pq, pandas as pd, numpy as np, re, sys, os
from deepecg_bench.qagen import build_full_test_qa as B
S=sys.argv[1]
pf=pq.ParquetFile('/media/data1/datasets/ECG_Tokenizer/combined_train_qa_m5000k_h5000k_weighted.parquet')
t=pf.read_row_group(pf.metadata.num_row_groups-1).to_pandas()
t=t[t.dataset=='mhi']
names=t.waveform_name.drop_duplicates().sample(6000,random_state=0)
t=t[t.waveform_name.isin(names)]
drop=[c for c in ['prompt','prompt_category','prompt_weight','generated_answer','has_special_question','special_question_category'] if c in t.columns]
ecg=t.drop(columns=drop).drop_duplicates('waveform_name')
ecg.to_parquet(f'{S}/train_sample_ecgs.parquet',index=False)
err=B.build(f'{S}/train_sample_ecgs.parquet',f'{S}/train_sample_benchfmt_qa.parquet',workers=16)
n=pd.read_parquet(f'{S}/train_sample_benchfmt_qa.parquet',columns=['waveform_name','prompt_category','generated_answer'])
print('ECGs',len(ecg),'benchmark-format pairs',len(n),'errors',err)
old=t[['waveform_name','prompt_category','generated_answer']].drop_duplicates(['waveform_name','prompt_category'])
m=old.merge(n,on=['waveform_name','prompt_category'],suffixes=('_train','_bench'))
canon=lambda s: re.sub(r'[^a-z0-9<>=]','',str(s).lower())
m['same']=m.generated_answer_train==m.generated_answer_bench; m['same_canon']=m.generated_answer_train.map(canon)==m.generated_answer_bench.map(canon)
m['w_train']=m.generated_answer_train.str.split().str.len(); m['w_bench']=m.generated_answer_bench.str.split().str.len()
print(m.groupby('prompt_category').agg(n=('same','size'),identical=('same','mean'),identical_ignoring_punctuation=('same_canon','mean'),words_train=('w_train','median'),words_bench=('w_bench','median')).round(3).to_string())
print('question types per ECG: training set %.2f, benchmark rule %.2f'%(len(old)/old.waveform_name.nunique(),len(n)/n.waveform_name.nunique()))
print('training categories absent from the benchmark rule:',sorted(set(old.prompt_category)-set(n.prompt_category))[:20])
os.remove(f'{S}/train_sample_ecgs.parquet'); os.remove(f'{S}/train_sample_benchfmt_qa.parquet')
