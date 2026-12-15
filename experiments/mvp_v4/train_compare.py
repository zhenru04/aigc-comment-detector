"""One paired seed, identical v3 splits; both arms select by intent validation CE."""
from common import *
from fit import torch_fit,fixed_fit
from experiment_v2 import fit_temperature
from scipy.special import expit
from sklearn.metrics import roc_auc_score,average_precision_score,log_loss,f1_score
import time,math

def metric(d):
    y=d.intent.eq('poisoned').to_numpy();p=d.p_poisoned.to_numpy()
    return {'n':len(d),'risk_n':int(y.sum()),'auroc':float(roc_auc_score(y,p)) if len(set(y))==2 else None,
      'average_precision':float(average_precision_score(y,p)) if len(set(y))==2 else None,
      'log_loss':float(log_loss(y,p,labels=[0,1])),
      'macro_f1_at_half':float(f1_score(y,p>=.5,average='macro',labels=[0,1],zero_division=0)),
      'risk_detected_at_half':int(((p>=.5)&y).sum()),'note':'threshold .5 diagnostics are not automatic-disposition results'}

def execute(d,fold,intent_only,protocol):
    name='intent_only' if intent_only else 'dual_intent_selected'
    dest=OUT/'B'/name/f'fold{fold}';dest.mkdir(parents=True,exist_ok=True)
    sig=sha(OUT/'training_protocol.json')
    if (dest/'metrics.json').exists():
        assert read(dest/'metrics.json')['signature']==sig
        print('resume complete',name,fold,flush=True);return
    reference=ROOT/f'results/v3/roberta_weighted/fold{fold}'
    split=csv(reference/'split.csv');train=d[d.id.isin(split[split.role=='outer_train'].id)].copy();test=d[d.id.isin(split[split.role=='outer_test'].id)].copy()
    assert not set(train.cluster_id)&set(test.cluster_id)
    split.to_csv(dest/'split.csv',index=False)
    base=read(ROOT/'results/v3/protocol_v3.json')['base'];seed=42+fold;parts=[];metas=[];started=time.perf_counter()
    print('BEGIN',name,'fold',fold,'train',len(train),'test',len(test),flush=True)
    for k in range(1,4):
        sub=dest/f'inner{k}';sub.mkdir(exist_ok=True);sp=csv(reference/f'inner{k}/split.csv')
        groups={role:train[train.id.isin(sp[sp.role==role].id)].copy() for role in ['fit','early_stop','calibration']}
        fit,early,cal=[groups[x] for x in ['fit','early_stop','calibration']]
        assert not set(fit.cluster_id)&set(cal.cluster_id) and not set(early.cluster_id)&set(cal.cluster_id)
        sp.to_csv(sub/'split.csv',index=False)
        if (sub/'training.json').exists() and (sub/'calibration_predictions.csv').exists():
            meta=read(sub/'training.json');part=csv(sub/'calibration_predictions.csv');assert set(part.id)==set(cal.id)
        else:
            begin=time.perf_counter()
            _,cm,meta=torch_fit(fit,early,cal,'weighted',seed+k,base,str(ROOT/'models/roberta_dual_head'),[1e-5,2e-5],12,intent_only=intent_only)
            meta['wall_seconds']=time.perf_counter()-begin
            part=cal[['id','source','intent','quadrant','domain','generator','cluster_id']].copy()
            part['source_margin']=cm[:,0] if not intent_only else np.nan;part['intent_margin']=cm[:,1];part['inner_fold']=k
            part.to_csv(sub/'calibration_predictions.csv',index=False);dump(sub/'training.json',meta)
        parts.append(part);metas.append(meta)
    cal=pd.concat(parts,ignore_index=True);assert cal.id.is_unique and set(cal.id)==set(train.id)
    ti=fit_temperature(cal.intent_margin,cal.intent.eq('poisoned'))
    ts=fit_temperature(cal.source_margin,cal.source.eq('ai')) if not intent_only else None
    cal['p_poisoned']=expit(cal.intent_margin/ti);cal['p_ai']=expit(cal.source_margin/ts) if ts else np.nan
    cal.to_csv(dest/'calibration_predictions.csv',index=False)
    lr=max(set(m['learning_rate'] for m in metas),key=lambda x:(sum(m['learning_rate']==x for m in metas),x))
    epochs=int(math.floor(float(np.median([m['best_epoch'] for m in metas if m['learning_rate']==lr]))+.5))
    tm,meta=fixed_fit(train,test,'weighted',seed,base,lr,epochs,intent_only=intent_only)
    pred=test[['id','source','intent','quadrant','domain','generator','cluster_id']].copy()
    pred['source_margin']=tm[:,0] if not intent_only else np.nan;pred['intent_margin']=tm[:,1]
    pred['p_poisoned']=expit(tm[:,1]/ti);pred['p_ai']=expit(tm[:,0]/ts) if ts else np.nan
    pred.to_csv(dest/'predictions.csv',index=False)
    dump(dest/'training.json',{'inner':metas,'final_refit':meta,'run_wall_seconds':time.perf_counter()-started,'intent_only':intent_only})
    dump(dest/'calibration.json',{'intent_temperature':ti,'source_temperature':ts,'intent_only':intent_only,'selection':'inner OOF'})
    dump(dest/'metrics.json',{'signature':sig,'overall':metric(pred)})
    print('DONE',name,fold,'seconds',time.perf_counter()-started,flush=True)

def main():
    import torch
    protocol=freeze();assert torch.cuda.is_available(),'CUDA unavailable; do not silently run a slow full CPU experiment'
    p=OUT/'training_protocol.json'
    code={f:sha(OUT/f) for f in ['fit.py','train_compare.py','common.py','policy_eval.py']}
    if p.exists():assert read(p)['code_hashes']==code
    else:dump(p,{'base_protocol_sha256':sha(OUT/'protocol.json'),'code_hashes':code,'B':protocol['B'],'device':torch.cuda.get_device_name(0),'default_budget':None})
    d=csv(ROOT/'data/governance_v3/clustered.csv')
    for fold in range(1,6):
        for intent_only in [False,True]:execute(d,fold,intent_only,protocol)
    summary={}
    from policy_eval import evaluate
    for name in ['dual_intent_selected','intent_only']:
        pred=pd.concat([csv(OUT/f'B/{name}/fold{i}/predictions.csv').assign(fold=i) for i in range(1,6)],ignore_index=True)
        assert pred.id.is_unique and set(pred.id)==set(d.id)
        pred.to_csv(OUT/f'B/{name}/outer_predictions.csv',index=False)
        summary[name]={'overall':metric(pred),'by_source':{s:metric(g) for s,g in pred.groupby('source')},
          'by_generator':{s:metric(g) for s,g in pred.groupby('generator')},
          'by_fold':{str(i):metric(g) for i,g in pred.groupby('fold')},
          'total_seconds':sum(read(OUT/f'B/{name}/fold{i}/training.json')['run_wall_seconds'] for i in range(1,6))}
        evaluate(OUT/'B'/name,name)
    dump(OUT/'B/summary.json',summary)
    print('ALL_PAIRED_TRAINING_COMPLETE',json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
