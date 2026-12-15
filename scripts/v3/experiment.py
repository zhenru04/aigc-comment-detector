"""One fixed v3 run: grouped 3-way cross-fitted calibration inside each outer train."""
import os,sys,json,time,shutil,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'backend')]
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import numpy as np,pandas as pd
from scipy.special import expit
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score,roc_auc_score
import experiment_v2 as v2
from rule_engine import detect
OUT=ROOT/'results/v3';DATA=ROOT/'data/governance_v3'

def fixed_fit(train,test,mode,seed,base,lr,epochs,save_dir=None):
    """Fresh final refit; budget chosen only from inner early-stop fits, no test selection."""
    import torch
    from transformers import AutoTokenizer,get_linear_schedule_with_warmup
    from model_def import DualHeadRobertaClassifier
    v2.seed_all(seed);torch.set_num_threads(4)
    train=v2.training_subset(train,mode,seed).reset_index(drop=True);single=mode=='source_control'
    device='cuda' if torch.cuda.is_available() else 'cpu'
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models/roberta_dual_head'),local_files_only=True)
    enc=[tok(f.text.tolist(),max_length=256,truncation=True,padding='max_length',return_tensors='pt') for f in [train,test]]
    ys=torch.tensor(np.stack([(train.source=='human').astype(int),(train.intent=='poisoned').astype(int)],1),dtype=torch.long)
    def batches(which,shuffle=False):
        order=torch.randperm(len(enc[which]['input_ids'])) if shuffle else torch.arange(len(enc[which]['input_ids']))
        for ids in order.split(16):
            length=int(enc[which]['attention_mask'][ids].sum(1).max())
            yield ids,{k:v[ids,:length].to(device) for k,v in enc[which].items()}
    model=DualHeadRobertaClassifier(base).to(device)
    if single:
        for p in model.intent_head.parameters():p.requires_grad=False
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=.01)
    # Keep the 12-epoch schedule horizon used in inner fits even when refit stops earlier.
    steps=math.ceil(len(train)/16)*12
    sched=get_linear_schedule_with_warmup(opt,int(.1*steps),steps)
    weights=[(len(train)/(2*torch.bincount(ys[:,k],minlength=2).float().clamp_min(1))).to(device) if mode=='weighted' else None for k in [0,1]]
    history=[];started=time.perf_counter()
    for epoch in range(epochs):
        model.train();total=0;begin=time.perf_counter()
        for ids,b in batches(0,True):
            y=ys[ids].to(device);opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
                s,i=model(**b);loss=torch.nn.functional.cross_entropy(s,y[:,0],weight=weights[0])
                if not single:loss=.5*loss+.5*torch.nn.functional.cross_entropy(i,y[:,1],weight=weights[1])
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step();sched.step();total+=float(loss.detach())*len(ids)
        history.append({'epoch':epoch+1,'train_loss':total/len(train),'seconds':time.perf_counter()-begin})
        print('refit',mode,epoch+1,'loss',round(total/len(train),4),flush=True)
    model.eval();margins=[]
    with torch.inference_mode():
        for _,b in batches(1):
            with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):s,i=model(**b)
            margins.append(torch.stack([s[:,0]-s[:,1],i[:,1]-i[:,0]],1).float().cpu().numpy())
    if save_dir:
        save_dir.mkdir(parents=True,exist_ok=True)
        torch.save({'model_state_dict':{k:v.cpu() for k,v in model.state_dict().items()},'config':{'model_name':base,'dropout':.3,'max_length':256},'source_temperature':1.,'intent_temperature':1.},save_dir/'model_bundle.pt')
        tok.save_pretrained(save_dir);model.encoder.config.save_pretrained(save_dir)
    meta={'n_train':len(train),'learning_rate':lr,'epochs':epochs,'history':history,'device':device,'seed':seed,'wall_seconds':time.perf_counter()-started,'fresh_base':base}
    del model,opt,sched
    if device=='cuda':torch.cuda.empty_cache()
    return np.concatenate(margins),meta

def single_metrics(frame,pred,accept,p):
    y=(frame.source=='ai').to_numpy();err=pred!=y;q=frame.quadrant=='Q3'
    return {'n':len(frame),'human_false_positive':v2.wilson(int(pred[~y].sum()),int((~y).sum())),
      'ai_detection':v2.wilson(int(pred[y].sum()),int(y.sum())),'abstention':v2.wilson(int((~accept).sum()),len(frame)),
      'source_macro_f1':float(f1_score(y,pred,average='macro')),'source_auroc':float(roc_auc_score(y,p)),
      'q3_as_ai':v2.wilson(int(pred[q].sum()),int(q.sum())),
      'accepted_source_error':v2.wilson(int(err[accept].sum()),int(accept.sum())),
      'intent_macro_f1':None,'note':'source-only; no trained intent output'}

def rules(frame):
    ans=[]
    for t in frame.text:
        r=detect(t);ans.append(r['risk_score']>=25 or any(x.get('tier')=='HIGH' for x in r['evidence_tags']))
    return np.array(ans)

def execute(name,train,test,kind,mode,seed,protocol):
    directory=OUT/name;directory.mkdir(parents=True,exist_ok=True)
    signature=v2.digest(OUT/'protocol_v3.json');finished=directory/'metrics.json'
    if finished.exists():
        assert v2.digest(DATA/'clustered.csv')==protocol['data_sha256']
        assert json.loads(finished.read_text())['signature']==signature
        print('completed resume',name,flush=True);return
    assert not set(train.cluster_id)&set(test.cluster_id)
    started=time.perf_counter();single=mode=='source_control';demo=name=='demo'
    pd.concat([train[['id','cluster_id']].assign(role='outer_train'),test[['id','cluster_id']].assign(role='demo_holdout' if demo else 'outer_test')]).to_csv(directory/'split.csv',index=False)
    inner=StratifiedGroupKFold(3,shuffle=True,random_state=seed);oof=[];metas=[]
    print('RUN',name,'train/test',len(train),len(test),flush=True)
    for k,(tr,va) in enumerate(inner.split(train,train.quadrant,train.cluster_id),1):
        pool=train.iloc[tr].copy();cal=train.iloc[va].copy();sub=directory/f'inner{k}';sub.mkdir(exist_ok=True)
        # No calibration row is used for optimizer updates, LR choice, or early stopping.
        fit,early=v2.split_inner(pool,seed+100+k)
        v2.verify_split(fit,early,cal)
        if kind=='tfidf':fit=pool;early=pool.iloc[:0]
        pd.concat([a[['id','cluster_id']].assign(role=r) for a,r in [(fit,'fit'),(early,'early_stop'),(cal,'calibration')]]).to_csv(sub/'split.csv',index=False)
        before=time.perf_counter()
        if (sub/'training.json').exists() and (sub/'calibration_predictions.csv').exists():
            part=pd.read_csv(sub/'calibration_predictions.csv');meta=json.loads((sub/'training.json').read_text())
            assert set(part.id)==set(cal.id)
        else:
            if kind=='tfidf':_,cm,meta=v2.classical(fit,cal,cal,'tfidf','weighted',seed+k)
            else:_,cm,meta=v2.torch_fit(fit,early,cal,mode,seed+k,protocol['base'],str(ROOT/'models/roberta_dual_head'),protocol['lrs'],12)
            meta['wall_seconds']=time.perf_counter()-before
            part=cal[['id','source','intent','quadrant','domain','generator','cluster_id']].assign(source_margin=cm[:,0],intent_margin=cm[:,1],inner_fold=k)
            part.to_csv(sub/'calibration_predictions.csv',index=False);v2.dump(sub/'training.json',meta)
        metas.append(meta);oof.append(part)
    cal=pd.concat(oof,ignore_index=True);assert cal.id.is_unique and set(cal.id)==set(train.id)
    y=np.stack([(cal.source=='ai').astype(int),(cal.intent=='poisoned').astype(int)],1);cm=cal[['source_margin','intent_margin']].to_numpy()
    temps=[v2.fit_temperature(cm[:,0],y[:,0]),v2.fit_temperature(cm[:,1],y[:,1]) if not single else 1.]
    pc=expit(cm/temps);cut=v2.ai_threshold(pc[:,0],y[:,0],.05)
    conf=v2.confidence(pc[:,0],pc[:,1],cut,single);err=(pc[:,0]>=cut)!=y[:,0]
    if not single:err=err|((pc[:,1]>=.5)!=y[:,1])
    reject,curve=v2.rejection_threshold(conf,err,.05)
    pd.DataFrame(curve).to_csv(directory/'calibration_risk_coverage.csv',index=False)
    # cal has no text; join by ID before rule comparisons.
    caltext=cal.merge(train[['id','text']],on='id',validate='one_to_one')
    r=rules(caltext);fused_reject=reject;fusion=False
    if not single:
        fused_err=((pc[:,0]>=cut)!=y[:,0])|(((pc[:,1]>=.5)|r)!=y[:,1])
        fused_reject,fcurve=v2.rejection_threshold(conf,fused_err,.05)
        pd.DataFrame(fcurve).to_csv(directory/'calibration_fused_risk_coverage.csv',index=False)
        fusion=bool(f1_score(y[:,1],(pc[:,1]>=.5)|r,average='macro')>f1_score(y[:,1],pc[:,1]>=.5,average='macro'))
    policy={'source_threshold':cut,'abstain_threshold':fused_reject if fusion else reject,'model_only_abstain_threshold':reject,'model_plus_rules_abstain_threshold':fused_reject,
       'source_temperature':temps[0],'intent_temperature':temps[1],'fusion_enabled':fusion,'selection_data':'inner 3-fold out-of-fold predictions only',
       'target_validation_fpr':.05,'target_validation_joint_error':.05,'empirical_targets_not_guarantees':True,'data_signature':signature,
       'confidence_definition':'source chosen-label probability' if single else 'min(source chosen-label probability, intent max probability)',
       'calibration_n':len(cal),'calibration_human_n':int((cal.source=='human').sum()),'refit_transfer_note':'OOF calibration is transferred to final refit; finite-sample score distribution may shift'}
    cal.assign(p_ai=pc[:,0],p_poisoned=pc[:,1]).to_csv(directory/'calibration_predictions.csv',index=False)
    v2.dump(directory/'policy.json',policy)
    before=time.perf_counter();save_dir=ROOT/'models/v3' if demo else None
    if kind=='tfidf':_,tm,final_meta=v2.classical(train,test,test,'tfidf','weighted',seed)
    else:
        lr=max(set(m['learning_rate'] for m in metas),key=lambda x:(sum(m['learning_rate']==x for m in metas),x))
        epochs=int(math.floor(float(np.median([m['best_epoch'] for m in metas if m['learning_rate']==lr]))+.5))
        tm,final_meta=fixed_fit(train,test,mode,seed,protocol['base'],lr,epochs,save_dir)
    final_meta['wall_seconds']=time.perf_counter()-before
    v2.dump(directory/'training.json',{'inner':metas,'final_refit':final_meta,'inner_wall_seconds':sum(m['wall_seconds'] for m in metas),'refit_wall_seconds':final_meta['wall_seconds'],'run_wall_seconds':time.perf_counter()-started})
    pt=expit(tm/temps);sp=pt[:,0]>=cut;ip=pt[:,1]>=.5;c=v2.confidence(pt[:,0],pt[:,1],cut,single);accepted=c>=reject;rt=rules(test)
    preds=test[['id','source','intent','quadrant','generator','domain','cluster_id']].copy().assign(source_margin=tm[:,0],intent_margin=tm[:,1],p_ai=pt[:,0],p_poisoned=pt[:,1],source_pred=sp,intent_pred=ip,confidence=c,accepted=accepted,rule_rescue=rt,source_threshold=cut,abstain_threshold=reject)
    preds.to_csv(directory/('holdout_predictions.csv' if demo else 'predictions.csv'),index=False)
    report={'signature':signature,'model_only':single_metrics(test,sp,accepted,pt[:,0]) if single else v2.evaluate_predictions(test,sp,ip,accepted),'single_source_control':single}
    if not single:report['model_plus_rules']=v2.evaluate_predictions(test,sp,ip|rt,c>=fused_reject)
    if demo:
        import torch
        bundle=torch.load(save_dir/'model_bundle.pt',map_location='cpu',weights_only=False);bundle.update(source_temperature=temps[0],intent_temperature=temps[1],policy=policy)
        torch.save(bundle,save_dir/'model_bundle.pt');v2.dump(save_dir/'policy.json',policy)
        for f in ['brand_policy.json','brand_lexicon.txt']:shutil.copy2(DATA/f,save_dir/f)
        report={'signature':signature,'note':'demo model; holdout predictions saved for audit, not included in CV metrics'}
    v2.dump(finished,report);print('DONE',name,flush=True)

def main():
    protocol=json.loads((OUT/'protocol_v3.json').read_text(encoding='utf-8'))
    assert v2.digest(DATA/'clustered.csv')==protocol['data_sha256']
    assert v2.digest(DATA/'brand_policy.json')==protocol['brand_policy_sha256']
    for rel,h in protocol['code_hashes'].items():assert v2.digest(ROOT/rel)==h,rel
    df=pd.read_csv(DATA/'clustered.csv');folds=pd.read_csv(DATA/'outer_folds.csv').set_index('id').fold
    for i in range(1,6):
        test=df[df.id.map(folds)==i];train=df[df.id.map(folds)!=i]
        for name,kind,mode in [('roberta_weighted','roberta','weighted'),('tfidf','tfidf','weighted'),('roberta_source_control','roberta','source_control')]:
            execute(f'{name}/fold{i}',train,test,kind,mode,42+i,protocol)
    # Preserve the v2 demo holdout IDs, expanded if a new grouping crosses that boundary.
    old=pd.read_csv(ROOT/'results/v2/demo/split.csv');held=set(old.loc[old.role=='validation','id']);groups=set(df.loc[df.id.isin(held),'cluster_id'])
    train=df[~df.cluster_id.isin(groups)];holdout=df[df.cluster_id.isin(groups)]
    execute('demo',train,holdout,'roberta','weighted',42,protocol)

if __name__=='__main__':main()
