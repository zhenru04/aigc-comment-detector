"""Preregistered screening experiment; v3 data/models/results stay untouched."""
import os,sys,json,time,hashlib
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'backend_v3')]
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import numpy as np,pandas as pd,joblib,jieba
from scipy.special import expit
from sklearn.pipeline import FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import StratifiedGroupKFold
from experiment_v2 import fit_temperature,wilson
from rule_engine import detect
from preprocessing_v3 import mask_brands
from screening_tokens import tokenize

def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def guard(text):
    r=detect(text)
    return r['risk_score']>=25 or any(t.get('tier')=='HIGH' for t in r['evidence_tags'])
def gate(p,positive,forced):
    # A safety-oriented DEVELOPMENT starting point, not a guarantee of zero deployment misses.
    eligible=positive&~forced
    return min(.5,float(np.min(p[eligible]))) if eligible.any() else .5
def summary(positive,fast,review,called):
    return {'n':len(positive),'fast_pass':wilson(int(fast.sum()),len(fast)),
      'roberta_calls':wilson(int(called.sum()),len(called)),
      'human_queue':wilson(int(review.sum()),len(review)),
      'review_precision':wilson(int((positive&review).sum()),int(review.sum())),
      'risk_review_recall':wilson(int((positive&review).sum()),int(positive.sum())),
      'missed_risk':wilson(int((positive&~review).sum()),int(positive.sum())),
      'normal_sent_to_review':wilson(int((~positive&review).sum()),int((~positive).sum())),
      'fast_pass_missed_risk':int((fast&positive).sum()),
      'note':'Review is requested, not performed; weak dataset labels are proxy truth. No human accuracy assumed.'}

def freeze():
    target=OUT/'protocol.json';assert not target.exists(),'One preregistered run; do not replace protocol'
    inputs={}
    for n in ['tfidf','roberta_weighted']:
        for i in range(1,6):
            for f in ['predictions.csv','calibration_predictions.csv','policy.json']:
                p=ROOT/f'results/v3/{n}/fold{i}/{f}';inputs[str(p.relative_to(ROOT)).replace('\\','/')]=sha(p)
    for rel in ['data/governance_v3/clustered.csv','models/v3/model_bundle.pt','models/v3/brand_policy.json','results/v3/demo/split.csv','models/v3/policy.json']:
        inputs[rel]=sha(ROOT/rel)
    p={'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'goal':'reduce expensive inference and human review while tracing missed manipulation labels',
       'scope':'optional stage-1 intent screener; reuse v3 RoBERTa, no new corpus or labels, no UI replacement',
       'pipeline':'TFIDF low-risk pass; all other inputs to existing dual-head RoBERTa+rules; flagged OR abstained goes to human queue',
       'stage1_gate':'strict p_poisoned < threshold; threshold <= .5; largest coverage with zero labeled positive fast-passes on inner OOF; existing HIGH/risk>=25 rules force escalation',
       'zero_empirical_miss_is_not_guarantee':True,
       'source':'not used to fast-pass; stage1 output source=not_assessed, quadrant=null',
       'outer_evaluation':'paired existing v3 OOF predictions; thresholds selected only from each outer-training pool inner OOF; same data reused, development evaluation',
       'full_roberta_baseline':'same saved fold policy; review if fused intent positive or reject. Not just abstention fraction.',
       'demo_training':'TFIDF intent only, fixed v3 word+char features and balanced LinearSVC; grouped inner3 OOF for temperature+gate on v3 demo training IDs; refit all those IDs; v3 demo holdout unchanged',
       'benchmark':'all demo holdout rows; warmed serial batch=1, 3 repetitions per mode, deterministic shuffled order, alternate mode order; actual inference calls, no cached neural predictions; GPU synchronized; excludes initialization',
       'unmeasured':['production concurrency throughput','real review time/accuracy','new-domain generalization','campaign behavior','true manipulation causality'],
       'script_sha256':sha(__file__),'input_hashes':inputs}
    dump(target,p)

def evaluate_existing(df):
    guards=df.set_index('id').text.map(guard);allrows=[];policies=[]
    for i in range(1,6):
        tr=ROOT/f'results/v3/tfidf/fold{i}';rr=ROOT/f'results/v3/roberta_weighted/fold{i}'
        cal=pd.read_csv(tr/'calibration_predictions.csv');r_cal=pd.read_csv(rr/'calibration_predictions.csv')
        assert set(cal.id)==set(r_cal.id)
        th=gate(cal.p_poisoned.to_numpy(),(cal.intent=='poisoned').to_numpy(),cal.id.map(guards).to_numpy())
        cfast=(cal.p_poisoned.to_numpy()<th)&~cal.id.map(guards).to_numpy()
        assert not ((cal.intent=='poisoned').to_numpy()&cfast).any()
        a=pd.read_csv(tr/'predictions.csv');b=pd.read_csv(rr/'predictions.csv');pol=load(rr/'policy.json')
        assert set(a.id)==set(b.id) and not set(a.id)&set(cal.id)
        a=a[['id','p_poisoned']].rename(columns={'p_poisoned':'tfidf_p_poisoned'}).merge(b,on='id',validate='one_to_one')
        forced=a.id.map(guards).to_numpy();fast=(a.tfidf_p_poisoned.to_numpy()<th)&~forced
        base_review=((a.p_poisoned>=.5).to_numpy() | (forced if pol['fusion_enabled'] else False) | (a.confidence<pol['abstain_threshold']).to_numpy())
        a=a[['id','source','intent','quadrant','domain','generator']].assign(fold=i,stage1_threshold=th,forced_by_rule=forced,fast_pass=fast,roberta_called=~fast,baseline_review=base_review,cascade_review=(~fast)&base_review)
        allrows.append(a);policies.append({'fold':i,'threshold':th,'calibration_n':len(cal),'calibration_positives':int((cal.intent=='poisoned').sum()),'calibration_fast_passes':int(cfast.sum()),'calibration_fast_pass_positive':0,
          'source':f'results/v3/tfidf/fold{i}/calibration_predictions.csv'})
    out=pd.concat(allrows,ignore_index=True);assert out.id.is_unique and set(out.id)==set(df.id)
    out.to_csv(OUT/'outer_routing.csv',index=False);dump(OUT/'fold_policies.json',policies)
    y=(out.intent=='poisoned').to_numpy();none=np.zeros(len(out),dtype=bool)
    metrics={'baseline_full_roberta':summary(y,none,out.baseline_review.to_numpy(),~none),
             'cascade':summary(y,out.fast_pass.to_numpy(),out.cascade_review.to_numpy(),out.roberta_called.to_numpy()),
             'subgroups':{},'newly_missed_vs_full_roberta_ids':out.loc[y&out.baseline_review&~out.cascade_review,'id'].tolist(),
             'source_file':'experiments/cascade_v1/outer_routing.csv'}
    for q,a in out.groupby('quadrant'):
        metrics['subgroups'][q]={'n':len(a),'baseline_review':int(a.baseline_review.sum()),'cascade_review':int(a.cascade_review.sum()),'fast_pass':int(a.fast_pass.sum())}
    dump(OUT/'evaluation.json',metrics)

def fit_tfidf(train,seed):
    vectorizer=FeatureUnion([('char',TfidfVectorizer(analyzer='char',ngram_range=(2,4),max_features=30000,sublinear_tf=True)),
        ('word',TfidfVectorizer(tokenizer=tokenize,token_pattern=None,ngram_range=(1,2),max_features=15000,sublinear_tf=True))])
    x=vectorizer.fit_transform(train.text);model=LinearSVC(class_weight='balanced',random_state=seed)
    model.fit(x,train.intent=='poisoned');return vectorizer,model

def train_demo(df):
    split=pd.read_csv(ROOT/'results/v3/demo/split.csv');train=df[df.id.isin(split.loc[split.role=='outer_train','id'])].reset_index(drop=True)
    hold=df[df.id.isin(split.loc[split.role=='demo_holdout','id'])].reset_index(drop=True)
    assert not set(train.cluster_id)&set(hold.cluster_id)
    oof=[];timings=[];started=time.perf_counter()
    for k,(a,b) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(train,train.quadrant,train.cluster_id),1):
        tr=train.iloc[a];va=train.iloc[b];assert not set(tr.cluster_id)&set(va.cluster_id)
        begin=time.perf_counter();v,m=fit_tfidf(tr,42+k);marg=m.decision_function(v.transform(va.text))
        oof.append(va[['id','intent','cluster_id']].assign(inner_fold=k,margin=marg,forced=va.text.map(guard)))
        timings.append({'fold':k,'fit_n':len(tr),'calibration_n':len(va),'seconds':time.perf_counter()-begin})
        pd.concat([tr[['id','cluster_id']].assign(role='train'),va[['id','cluster_id']].assign(role='calibration')]).to_csv(OUT/f'demo_inner{k}_split.csv',index=False)
    cal=pd.concat(oof,ignore_index=True);assert cal.id.is_unique and set(cal.id)==set(train.id)
    y=(cal.intent=='poisoned').to_numpy();temp=fit_temperature(cal.margin.to_numpy(),y);prob=expit(cal.margin.to_numpy()/temp);th=gate(prob,y,cal.forced.to_numpy())
    cal.assign(p_poisoned=prob).to_csv(OUT/'demo_calibration.csv',index=False)
    v,m=fit_tfidf(train,42);joblib.dump({'vectorizer':v,'intent_model':m,'temperature':temp,'fast_pass_threshold':th,
        'preprocessing_sha256':sha(ROOT/'models/v3/brand_policy.json'),'note':'stage1 intent only; no automatic source or quadrant output'},OUT/'tfidf_screener.joblib')
    dump(OUT/'demo_training.json',{'train_n':len(train),'holdout_n':len(hold),'inner_fits':timings,'total_seconds':time.perf_counter()-started,'temperature':temp,'fast_pass_threshold':th,
         'source_split':'results/v3/demo/split.csv','calibration_file':'experiments/cascade_v1/demo_calibration.csv'})
    return hold

class Cascade:
    def __init__(self):
        # Same v3 fine model and rules, not an untrained or historical substitute.
        sys.path.insert(0,str(ROOT/'backend_v3'))
        import app
        app.init_models();assert app.ROBERTA_AVAILABLE
        self.app=app;self.small=joblib.load(OUT/'tfidf_screener.joblib');self.calls=0
        assert sha(ROOT/'models/v3/brand_policy.json')==self.small['preprocessing_sha256']
    def predict(self,text,mode='cascade'):
        if mode not in ['cascade','full_roberta']:raise ValueError(mode)
        normalized=mask_brands(text,ROOT/'models/v3/brand_policy.json');r=detect(normalized)
        forced=r['risk_score']>=25 or any(t.get('tier')=='HIGH' for t in r['evidence_tags'])
        if mode=='cascade':
            margin=self.small['intent_model'].decision_function(self.small['vectorizer'].transform([normalized]))[0]
            prob=float(expit(margin/self.small['temperature']))
            if prob<self.small['fast_pass_threshold'] and not forced:
                return {'decision':'screened_low_risk','needs_human_review':False,'roberta_called':False,'source':'not_assessed','quadrant':None}
        self.calls+=1
        prediction=self.app.roberta_predict(normalized,self.app.ROBERTA_BUNDLE)
        result=self.app.fuse(prediction,r,[],self.app.ROBERTA_BUNDLE['policy'])
        review=result['abstain'] or result.get('intent_label')=='poisoned'
        return {'decision':'needs_human_review' if review else 'pass','needs_human_review':review,'roberta_called':True,
                'source':result.get('source_label','uncertain'),'quadrant':result['quadrant']}

def benchmark(hold):
    import torch
    engine=Cascade();rng=np.random.default_rng(42)
    for text in hold.text.iloc[:5]:
        engine.predict(text,'full_roberta');engine.predict(text,'cascade')
    runs=[];rows=[]
    for repeat in range(3):
        order=rng.permutation(len(hold));modes=['full_roberta','cascade'] if repeat%2==0 else ['cascade','full_roberta']
        for mode in modes:
            if torch.cuda.is_available():torch.cuda.synchronize()
            start=time.perf_counter();before=engine.calls;one=[]
            for idx in order:
                row=hold.iloc[int(idx)];tick=time.perf_counter();res=engine.predict(row.text,mode);elapsed=time.perf_counter()-tick
                item={'id':row.id,'repeat':repeat,'mode':mode,'seconds':elapsed,**res};rows.append(item);one.append(item)
            if torch.cuda.is_available():torch.cuda.synchronize()
            seconds=time.perf_counter()-start;calls=engine.calls-before
            assert calls==sum(x['roberta_called'] for x in one)
            runs.append({'repeat':repeat,'mode':mode,'n':len(hold),'seconds':seconds,'comments_per_second_serial':len(hold)/seconds,'roberta_calls':calls,'human_queue':sum(x['needs_human_review'] for x in one),
              'latency_p50_ms':float(np.median([x['seconds'] for x in one])*1000),'latency_p95_ms':float(np.quantile([x['seconds'] for x in one],.95)*1000)})
    data=pd.DataFrame(rows);data.to_csv(OUT/'benchmark_rows.csv',index=False)
    for (_,mode),a in data.groupby(['id','mode']):
        assert a[['needs_human_review','roberta_called']].drop_duplicates().shape[0]==1,'Non-deterministic decisions across timing repeats'
    fast=data[~data.roberta_called];assert (fast.source=='not_assessed').all() and fast.quadrant.isna().all()
    dump(OUT/'benchmark.json',{'runs':runs,'device':str(engine.app.DEVICE),'note':'Warm single-request serial microbenchmark on current machine; not production load test or newly independent accuracy evaluation; initialization excluded'})
    return {'status':'passed','checks':['actual_neural_call_counter','fast_pass_has_no_source_or_quadrant_claim','deterministic_repeats','v3_brand_policy_identical']}

def main():
    if (OUT/'protocol.json').exists():
        fix=load(OUT/'implementation_fix.json');assert fix['corrected_script_sha256']==sha(__file__)
        assert fix['tokenizer_wrapper_sha256']==sha(OUT/'screening_tokens.py')
        assert all(sha(ROOT/f)==h for f,h in load(OUT/'protocol.json')['input_hashes'].items())
    else:freeze()
    df=pd.read_csv(ROOT/'data/governance_v3/clustered.csv')
    if not (OUT/'evaluation.json').exists():evaluate_existing(df)
    hold=train_demo(df);checks=benchmark(hold)
    p=load(OUT/'protocol.json');changed=[f for f,h in p['input_hashes'].items() if sha(ROOT/f)!=h];assert not changed,changed
    checks['input_files_unchanged']=len(p['input_hashes']);checks['all_inputs_preserved']=True;dump(OUT/'verification.json',checks)
    print(json.dumps({'evaluation':load(OUT/'evaluation.json'),'benchmark':load(OUT/'benchmark.json')},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
