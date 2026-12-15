"""New demo dual-head, same intent-based selection and unchanged demo holdout."""
from common import *
from fit import torch_fit,fixed_fit
from experiment_v2 import fit_temperature
from scipy.special import expit
from policy_eval import guard,fast_gate
import time,math,shutil

def main():
    import torch
    protocol=freeze();dest=OUT/'demo';dest.mkdir(exist_ok=True);modeldir=ROOT/'models/mvp_v4'
    frozen={'base_protocol_sha256':sha(OUT/'protocol.json'),'code_hashes':{n:sha(OUT/n) for n in ['train_demo.py','fit.py','common.py','policy_eval.py']},
            'split_sha256':sha(ROOT/'results/v3/demo/split.csv'),'seed':42,'selection':'intent validation CE','default_budget':None}
    if (dest/'protocol.json').exists():assert read(dest/'protocol.json')==frozen
    else:dump(dest/'protocol.json',frozen)
    if (dest/'complete.json').exists():print('demo already complete');return
    source=ROOT/'results/v3/demo';d=csv(ROOT/'data/governance_v3/clustered.csv');sp=csv(source/'split.csv')
    train=d[d.id.isin(sp[sp.role=='outer_train'].id)].copy();test=d[d.id.isin(sp[sp.role=='demo_holdout'].id)].copy()
    assert not set(train.cluster_id)&set(test.cluster_id)
    sp.to_csv(dest/'split.csv',index=False);metas=[];parts=[];base=read(ROOT/'results/v3/protocol_v3.json')['base'];start=time.perf_counter()
    for k in range(1,4):
        sub=dest/f'inner{k}';sub.mkdir(exist_ok=True);split=csv(source/f'inner{k}/split.csv');split.to_csv(sub/'split.csv',index=False)
        frames=[train[train.id.isin(split[split.role==role].id)].copy() for role in ['fit','early_stop','calibration']]
        fit,early,cal=frames
        if (sub/'training.json').exists():meta=read(sub/'training.json');part=csv(sub/'calibration_predictions.csv')
        else:
            tick=time.perf_counter();_,cm,meta=torch_fit(fit,early,cal,'weighted',42+k,base,str(ROOT/'models/roberta_dual_head'),[1e-5,2e-5],12)
            meta['wall_seconds']=time.perf_counter()-tick
            part=cal[['id','source','intent','quadrant','domain','generator','cluster_id']].copy();part['source_margin']=cm[:,0];part['intent_margin']=cm[:,1]
            part.to_csv(sub/'calibration_predictions.csv',index=False);dump(sub/'training.json',meta)
        parts.append(part);metas.append(meta)
    cal=pd.concat(parts,ignore_index=True);assert cal.id.is_unique and set(cal.id)==set(train.id)
    ts=fit_temperature(cal.source_margin,cal.source.eq('ai'));ti=fit_temperature(cal.intent_margin,cal.intent.eq('poisoned'))
    cal['p_ai']=expit(cal.source_margin/ts);cal['p_poisoned']=expit(cal.intent_margin/ti);cal.to_csv(dest/'calibration_predictions.csv',index=False)
    lr=max(set(m['learning_rate'] for m in metas),key=lambda x:(sum(m['learning_rate']==x for m in metas),x))
    epochs=int(math.floor(float(np.median([m['best_epoch'] for m in metas if m['learning_rate']==lr]))+.5))
    tm,meta=fixed_fit(train,test,'weighted',42,base,lr,epochs,save_dir=modeldir)
    hold=test[['id','source','intent','quadrant']].copy();hold['p_ai']=expit(tm[:,0]/ts);hold['p_poisoned']=expit(tm[:,1]/ti);hold.to_csv(dest/'holdout_predictions.csv',index=False)
    sourcepol=select_source(cal.p_ai,cal.source.eq('ai'));y=cal.intent.eq('poisoned').to_numpy()
    small=csv(ROOT/'experiments/cascade_v1/demo_calibration.csv').set_index('id');assert set(small.index)==set(cal.id)
    gc=cal.id.map(train.set_index('id').text.map(guard)).to_numpy();policies={}
    for rules_on in [False,True]:
        forced=gc if rules_on else np.zeros(len(cal),dtype=bool)
        fast=fast_gate(small.loc[cal.id,'p_poisoned'],y,forced)
        for alpha in protocol['alpha_grid']:
            for beta in protocol['beta_grid']:
                key=f'a{alpha:g}_b{beta:g}_r{int(rules_on)}';pol=select_intent(cal.p_poisoned,y,alpha,beta)
                policies[key]={**pol,**sourcepol,'rules_enabled':rules_on,'fast_threshold':fast}
    bundle=torch.load(modeldir/'model_bundle.pt',map_location='cpu',weights_only=False)
    bundle.update(source_temperature=ts,intent_temperature=ti)
    torch.save(bundle,modeldir/'model_bundle.pt')
    shutil.copy2(ROOT/'data/governance_v3/brand_policy.json',modeldir/'brand_policy.json')
    dump(modeldir/'policies.json',{'default_policy':None,'policies':policies,'selection':'inner OOF empirical development targets; not guarantees'})
    dump(dest/'training.json',{'inner':metas,'final_refit':meta,'seconds':time.perf_counter()-start})
    dump(dest/'complete.json',{'status':'complete','train_n':len(train),'holdout_n':len(test),'default_budget':None,
        'model_sha256':sha(modeldir/'model_bundle.pt'),'protocol_sha256':sha(OUT/'protocol.json'),
        'code_hashes':frozen['code_hashes'],'note':'demo model != evaluation models'})
    print('DEMO_COMPLETE',flush=True)

if __name__=='__main__':main()
