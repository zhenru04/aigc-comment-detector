"""Fixed development policies; empirical constraints, not population guarantees."""
import os,sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'backend_v3')]
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import numpy as np
import pandas as pd
from experiment_v2 import wilson

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def csv(p):return pd.read_csv(p,float_precision='round_trip')
def dump(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def freeze():
    p=OUT/'protocol.json'
    if p.exists():
        protocol=read(p)
        assert all(sha(ROOT/f)==h for f,h in protocol['inputs'].items())
        return protocol
    inputs=['data/governance_v3/clustered.csv','data/governance_v3/outer_folds.csv','data/governance_v3/brand_policy.json',
            'results/v3/protocol_v3.json','experiments/cascade_v1/outer_routing.csv','backend_v3/rule_engine.py']
    for method in ['roberta_weighted','tfidf']:
        for i in range(1,6):
            inputs += [f'results/v3/{method}/fold{i}/{f}' for f in ['predictions.csv','calibration_predictions.csv','policy.json']]
    protocol={'version':'mvp_v4','data':'unchanged v3; no acquisitions, label changes or error-based exclusions',
      'evaluation':'reused development data; frozen grid; no outer-performance selection of a default',
      'alpha_grid':[.005,.01,.02],'beta_grid':[.005,.01,.02,.05],'prevalence_scenarios':[.03,.06,.16],
      'default_budget':None,'source_error_target':.05,
      'threshold_method':'empirical inner OOF constraints only; NOT NP umbrella or a finite-sample population guarantee',
      'np_deferred_reason':'pooled cross-fitted scores plus final refit do not meet the independent held-out fixed-scorer assumptions',
      'np_reference':'https://pmc.ncbi.nlm.nih.gov/articles/PMC5804623/',
      'intent_policy':'p<tau_clean => pass; p>=tau_risk => flag; otherwise review; old rule only changes pass to review',
      'overlap_policy':'if tau_clean>tau_risk collapse both to midpoint, chosen from inner scores only',
      'source_policy':'AI if p>=s_hi; human if p<=s_lo; otherwise undetermined; never triggers intent review',
      'rules':'fixed existing HIGH or score>=25; no new words; pure model and inherited-rule results separate',
      'cascade':'inner zero-risk quick gate; same thresholds as full model; verify whole-chain inner constraints; no invented source for skipped model',
      'D':'existing errors, fixed lexical proxy, token lengths, 12-feature logistic probe, 5 blinded examples per source/intent/risk-type stratum',
      'probe':'standard scaler + logistic regression C=1 balanced max_iter=1000, same outer groups, no tuning',
      'B':{'seeds':[42],'methods':['intent_only','dual_intent_selected'],'split':'reuse exact v3 fit/early_stop/calibration IDs',
           'selection':'unweighted intent validation cross entropy for BOTH methods','training':'fresh original base; last two layers; v3 weights/LRs/12 epochs/patience retained',
           'loss':'intent-only weighted CE; dual .5 source weighted CE + .5 intent weighted CE',
           'expansion':'additional seeds deferred; one paired seed is not a stability claim'},
      'deployment':'UI changes only after comparable results; no automatic deletion or blocking',
      'inputs':{f:sha(ROOT/f) for f in inputs}}
    dump(p,protocol);return protocol

def candidates(p):return np.unique(np.r_[0.,p,np.nextafter(p,np.inf),1.000001])
def select_intent(p,y,alpha,beta):
    p=np.asarray(p);y=np.asarray(y,dtype=bool);assert y.any() and (~y).any()
    cand=candidates(p)
    clean=max(t for t in cand if np.mean(p[y]<t)<=alpha+1e-12)
    risk=min(t for t in cand if np.mean(p[~y]>=t)<=beta+1e-12)
    overlap=bool(clean>risk)
    if overlap:clean=risk=(clean+risk)/2
    return {'tau_clean':float(clean),'tau_risk':float(risk),'collapsed_overlap':overlap,'alpha':alpha,'beta':beta}

def intent_actions(p,policy,rule=None):
    p=np.asarray(p);lo=policy['tau_clean'];hi=policy['tau_risk'];assert lo<=hi
    a=np.where(p>=hi,'auto_flag',np.where(p<lo,'auto_pass','manual_review'))
    if rule is not None:a=np.where((a=='auto_pass')&np.asarray(rule,dtype=bool),'manual_review',a)
    return a

def select_source(p,is_ai,target=.05):
    p=np.asarray(p);y=np.asarray(is_ai,dtype=bool);assert y.any() and (~y).any()
    hi=min(t for t in candidates(p) if np.mean(p[~y]>=t)<=target+1e-12)
    cand=np.unique(np.r_[-.000001,np.nextafter(p,-np.inf),p,1.])
    lo=max(t for t in cand if np.mean(p[y]<=t)<=target+1e-12)
    # Preserve inclusive endpoint semantics without any overlapping decisions.
    if lo>=hi:
        mid=(lo+hi)/2;hi=mid;lo=np.nextafter(mid,-np.inf)
    return {'s_lo':float(lo),'s_hi':float(hi),'target':target}
def source_labels(p,policy):
    p=np.asarray(p)
    return np.where(p>=policy['s_hi'],'ai',np.where(p<=policy['s_lo'],'human','undetermined'))

def action_metrics(d,actions,source=None,called=None):
    y=d.intent.eq('poisoned').to_numpy();a=np.asarray(actions);pos=int(y.sum());neg=int((~y).sum())
    passed=a=='auto_pass';flag=a=='auto_flag';manual=a=='manual_review'
    l=wilson(int((passed&y).sum()),pos);f=wilson(int((flag&~y).sum()),neg)
    rr=wilson(int((manual&y).sum()),pos);rn=wilson(int((manual&~y).sum()),neg)
    t=wilson(int((flag&y).sum()),pos)
    result={'n':len(d),'L':l,'F':f,'R_risk':rr,'R_normal':rn,'T':t,'manual_n':int(manual.sum()),
            'auto_pass_n':int(passed.sum()),'auto_flag_n':int(flag.sum()),'dataset_prevalence':pos/len(d)}
    for label,mask in [('human_risk',d.source.eq('human').to_numpy()&y),('human_normal',d.source.eq('human').to_numpy()&~y)]:
        result[label]={'n':int(mask.sum()),'pass':int((passed&mask).sum()),'flag':int((flag&mask).sum()),'review':int((manual&mask).sum())}
    result['scenarios']={}
    for pi in [.03,.06,.16]:
        den=pi*t['rate']+(1-pi)*f['rate']
        result['scenarios'][str(pi)]={'precision':pi*t['rate']/den if den else None,'review_rate':pi*rr['rate']+(1-pi)*rn['rate'],
          'assumption':'fixed class-conditional score/decision distributions; hypothetical, not a platform prevalence estimate'}
    if source is not None:
        s=np.asarray(source);h=d.source.eq('human').to_numpy()
        result['source']={'evaluated':int((s!='not_assessed').sum()),'decided':int(np.isin(s,['human','ai']).sum()),
          'human_as_ai':wilson(int(((s=='ai')&h).sum()),int(h.sum())),
          'ai_as_human':wilson(int(((s=='human')&~h).sum()),int((~h).sum())),
          'undetermined':int((s=='undetermined').sum()),'not_assessed':int((s=='not_assessed').sum())}
    if called is not None:result['roberta_calls']=int(np.asarray(called).sum())
    return result
