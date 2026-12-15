"""Nested grouped evaluation; test rows never select weights, temperatures or thresholds.

All outputs are keyed by frozen data and protocol hashes. Resume only matching runs.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, os, random, sys, time
from pathlib import Path
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
sys.stdout.reconfigure(encoding='utf-8')
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, log_loss
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from govern_v2 import proportional_sample
from rule_engine import detect, TAG_TIER
from stylometric_features_v2 import extract_features

OUT=ROOT/'results/v2'; DATA=ROOT/'data/governance_v2'
SEED=42

def dump(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def seed_all(seed):
    random.seed(seed); np.random.seed(seed)
    import torch
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False

def wilson(k,n):
    if not n:return {'n':0,'events':0,'rate':None,'ci95':None}
    z=1.959963984540054; p=k/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den; half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return {'n':int(n),'events':int(k),'rate':float(p),'ci95':[float(center-half),float(center+half)]}

def fit_temperature(margins,y):
    def loss(logt):return log_loss(y,expit(margins/np.exp(logt)),labels=[0,1])
    r=minimize_scalar(loss,bounds=(-3,3),method='bounded')
    return float(np.exp(r.x))

def ai_threshold(p,y,target=.05):
    """Largest recall subject to empirical human FPR <= target, deterministic ties."""
    if not np.any(y==0):raise ValueError('Validation must contain humans')
    candidates=np.unique(np.r_[0.,p,np.nextafter(p,np.inf),1.000001])
    valid=[t for t in candidates if np.mean(p[y==0]>=t)<=target]
    return float(min(valid))

def confidence(p_source,p_intent,source_threshold,single=False):
    pred=p_source>=source_threshold
    # Confidence in the actual decision, not argmax when AI cutoff differs from .5.
    s=np.where(pred,p_source,1-p_source)
    return s if single else np.minimum(s,np.maximum(p_intent,1-p_intent))

def rejection_threshold(conf,errors,target=.05):
    curve=[]
    for t in np.unique(np.r_[0.,conf,1.000001]):
        keep=conf>=t; n=int(keep.sum()); k=int(errors[keep].sum())
        curve.append({'threshold':float(t),'coverage':float(keep.mean()),'accepted':n,
                      'errors':k,'error_rate':float(k/n) if n else None})
    valid=[r for r in curve if r['accepted'] and r['error_rate']<=target]
    chosen=max(valid,key=lambda r:(r['coverage'],-r['threshold']))['threshold'] if valid else 1.000001
    return chosen,curve

def split_inner(df,seed):
    splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed)
    for tr,va in splitter.split(df,df.quadrant,df.cluster_id):
        if df.iloc[tr].source.nunique()==2 and df.iloc[va].source.nunique()==2 and df.iloc[tr].intent.nunique()==2 and df.iloc[va].intent.nunique()==2:
            return df.iloc[tr].copy(),df.iloc[va].copy()
    raise ValueError('Cannot make an inner grouped split containing both labels')

def verify_split(train,val,test):
    for a,b in [(train,val),(train,test),(val,test)]:
        assert not set(a.id)&set(b.id),'ID leakage'
        assert not set(a.cluster_id)&set(b.cluster_id),'Cluster leakage'

def training_subset(train,mode,seed):
    if mode=='undersample':
        h=train[train.source=='human']; a=train[train.source=='ai']
        return pd.concat([h,proportional_sample(a,len(h),seed)])
    if mode=='source_control':
        h=train[train.source=='human']; a=train[train.source=='ai']
        ratio=(h.intent=='poisoned').mean(); clean=a[a.intent=='clean']; poison=a[a.intent=='poisoned']
        n=min(len(poison),int(round(len(clean)*ratio/max(1-ratio,1e-9))))
        return pd.concat([h,clean,proportional_sample(poison,n,seed)])
    return train

def classical(train,val,test,kind,mode,seed):
    train=training_subset(train,mode,seed)
    if kind=='tfidf':
        vectorizer=FeatureUnion([('char',TfidfVectorizer(analyzer='char',ngram_range=(2,4),max_features=30000,sublinear_tf=True)),
                                ('word',TfidfVectorizer(tokenizer=__import__('jieba').lcut,token_pattern=None,ngram_range=(1,2),max_features=15000,sublinear_tf=True))])
        X=vectorizer.fit_transform(train.text); V=vectorizer.transform(val.text); Z=vectorizer.transform(test.text)
    else:
        X=np.array([extract_features(t) for t in train.text]); V=np.array([extract_features(t) for t in val.text]); Z=np.array([extract_features(t) for t in test.text])
    vm=[];tm=[]
    for column,positive in [('source','ai'),('intent','poisoned')]:
        labels=(train[column]==positive).astype(int)
        model=LinearSVC(class_weight='balanced' if mode=='weighted' else None,random_state=seed) if kind=='tfidf' else RandomForestClassifier(n_estimators=200,max_depth=15,class_weight='balanced' if mode=='weighted' else None,n_jobs=-1,random_state=seed)
        model.fit(X,labels)
        if kind=='tfidf':v=model.decision_function(V);t=model.decision_function(Z)
        else:
            def margin(a):
                p=np.clip(model.predict_proba(a)[:,1],1e-6,1-1e-6);return np.log(p/(1-p))
            v=margin(V);t=margin(Z)
        vm.append(v);tm.append(t)
    return np.stack(vm,1),np.stack(tm,1),{'n_train':len(train),'hyperparameters':'historical baseline; no test tuning'}

def torch_fit(train,val,test,mode,seed,base,tokenizer_path,lrs,epochs,save_dir=None):
    import torch
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup
    from model_def import DualHeadRobertaClassifier
    torch.set_num_threads(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer=AutoTokenizer.from_pretrained(tokenizer_path,local_files_only=True)
    train=training_subset(train,mode,seed).reset_index(drop=True)
    val=val.reset_index(drop=True);test=test.reset_index(drop=True)
    single=mode=='source_control'
    def encode(df):
        if not len(df):return {'input_ids':torch.empty((0,256),dtype=torch.long),'attention_mask':torch.empty((0,256),dtype=torch.long)}
        return tokenizer(df.text.tolist(),truncation=True,max_length=256,padding='max_length',return_tensors='pt')
    encodings=[encode(frame) for frame in [train,val,test]]
    labels=[torch.tensor(np.stack([(frame.source=='human').astype(int),(frame.intent=='poisoned').astype(int)],1),dtype=torch.long) for frame in [train,val,test]]
    def batches(enc,ys,shuffle=False):
        order=torch.randperm(len(ys)) if shuffle else torch.arange(len(ys))
        for ids in order.split(16):
            if not len(ids):continue
            # Trim padded tail, retaining token alignment.
            length=int(enc['attention_mask'][ids].sum(1).max())
            yield {k:v[ids,:length].to(device) for k,v in enc.items()},ys[ids].to(device)
    def evaluate(model,which):
        model.eval();values=[];loss_sum=0
        with torch.inference_mode():
            for enc,ys in batches(encodings[which],labels[which]):
                with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
                    s,i=model(**enc)
                    loss=torch.nn.functional.cross_entropy(s,ys[:,0])
                    if not single:loss=.5*loss+.5*torch.nn.functional.cross_entropy(i,ys[:,1])
                loss_sum+=float(loss)*len(ys)
                values.append(torch.stack([s[:,0]-s[:,1],i[:,1]-i[:,0]],1).float().cpu().numpy())
        return np.concatenate(values) if values else np.empty((0,2)),loss_sum/max(len(labels[which]),1)
    best_overall=float('inf');best_state=None;best_lr=None;histories=[];best_epoch=0
    for lr in lrs:
        seed_all(seed)
        model=DualHeadRobertaClassifier(base).to(device)
        if single:
            for param in model.intent_head.parameters():param.requires_grad=False
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=.01)
        steps=int(np.ceil(len(train)/16))*epochs
        scheduler=get_linear_schedule_with_warmup(optimizer,num_warmup_steps=int(.1*steps),num_training_steps=steps)
        weights=[]
        for col in [0,1]:
            counts=torch.bincount(labels[0][:,col],minlength=2).float()
            weights.append((len(train)/(2*counts.clamp_min(1))).to(device) if mode=='weighted' else None)
        local_best=float('inf');patience=0
        for epoch in range(epochs):
            model.train();total=0.;n=0;start=time.time()
            for enc,ys in batches(encodings[0],labels[0],True):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
                    s,i=model(**enc)
                    loss=torch.nn.functional.cross_entropy(s,ys[:,0],weight=weights[0])
                    if not single:loss=.5*loss+.5*torch.nn.functional.cross_entropy(i,ys[:,1],weight=weights[1])
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step();scheduler.step()
                total+=float(loss.detach())*len(ys);n+=len(ys)
            vm,vl=evaluate(model,1)
            histories.append({'lr':lr,'epoch':epoch+1,'train_loss':total/n,'val_loss':vl,'seconds':time.time()-start})
            print(f'{mode} lr={lr} epoch={epoch+1} val={vl:.4f} seconds={time.time()-start:.1f}',flush=True)
            if vl<local_best-1e-5:local_best=vl;patience=0
            else:patience+=1
            if vl<best_overall:
                best_overall=vl;best_lr=lr;best_epoch=epoch+1
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if patience>=2:break
        del model,optimizer,scheduler
        if device=='cuda':torch.cuda.empty_cache()
    model=DualHeadRobertaClassifier(base).to(device);model.load_state_dict(best_state)
    vm,_=evaluate(model,1);tm,_=evaluate(model,2)
    if save_dir:
        save_dir.mkdir(parents=True,exist_ok=True)
        torch.save({'model_state_dict':best_state,'config':{'model_name':base,'dropout':.3,'max_length':256},
                    'source_temperature':1.,'intent_temperature':1.},save_dir/'model_bundle.pt')
        tokenizer.save_pretrained(save_dir);model.encoder.config.save_pretrained(save_dir)
    meta={'n_train':len(train),'learning_rate':best_lr,'best_epoch':best_epoch,'best_validation_loss':best_overall,'history':histories,
          'device':device,'seed':seed,'fresh_pretrained_base':base,'source_control':single}
    del model,best_state
    if device=='cuda':torch.cuda.empty_cache()
    return vm,tm,meta

def evaluate_predictions(frame,source_pred,intent_pred,accept):
    ys=(frame.source=='ai').to_numpy(); yi=(frame.intent=='poisoned').to_numpy()
    q=lambda s,i: np.where(s,np.where(i,'Q1','Q2'),np.where(i,'Q3','Q4'))
    errors=(source_pred!=ys)|(intent_pred!=yi)
    qpred=q(source_pred,intent_pred)
    result={'n':len(frame),'human_false_positive':wilson(int(source_pred[~ys].sum()),int((~ys).sum())),
      'ai_detection':wilson(int(source_pred[ys].sum()),int(ys.sum())),
      'abstention':wilson(int((~accept).sum()),len(frame)),
      'accepted_joint_error':wilson(int(errors[accept].sum()),int(accept.sum())),
      'rejected_would_be_wrong':wilson(int(errors[~accept].sum()),int((~accept).sum())),
      'source_macro_f1':float(f1_score(ys,source_pred,average='macro',zero_division=0)),
      'intent_macro_f1':float(f1_score(yi,intent_pred,average='macro',zero_division=0)),
      'intent_precision':float(precision_score(yi,intent_pred,zero_division=0)),
      'intent_recall':float(recall_score(yi,intent_pred,zero_division=0)),
      'joint_macro_f1':float(f1_score(frame.quadrant,qpred,labels=['Q1','Q2','Q3','Q4'],average='macro',zero_division=0)),
      'source_confusion_human_ai':confusion_matrix(ys,source_pred,labels=[False,True]).tolist(),
      'intent_confusion_clean_poisoned':confusion_matrix(yi,intent_pred,labels=[False,True]).tolist(),
      'quadrant_confusion':confusion_matrix(frame.quadrant,qpred,labels=['Q1','Q2','Q3','Q4']).tolist(),
      'quadrant_counts':frame.quadrant.value_counts().to_dict(),
      'q3_as_ai':wilson(int(source_pred[frame.quadrant=='Q3'].sum()),int((frame.quadrant=='Q3').sum())),
      'q3_joint_recall':wilson(int((qpred[frame.quadrant=='Q3']=='Q3').sum()),int((frame.quadrant=='Q3').sum())),
      'all_ai_accuracy':float(ys.mean()),'all_ai_human_false_positive':1.0 if (~ys).sum() else None}
    result['per_generator']={g:wilson(int(source_pred[frame.generator==g].sum()),int((frame.generator==g).sum())) for g in sorted(frame.loc[ys,'generator'].unique())}
    result['human_domains']={d:wilson(int(source_pred[(frame.domain==d)&~ys].sum()),int(((frame.domain==d)&~ys).sum())) for d in sorted(frame.loc[~ys,'domain'].unique())}
    result['ci_note']='Wilson 95% descriptive binomial intervals; clustered/fold dependence not modeled; not a future guarantee'
    return result

def run_one(name,train,val,test,kind,mode,args,signature,seed=SEED):
    directory=OUT/name;directory.mkdir(parents=True,exist_ok=True)
    finished=directory/'metrics.json'
    if finished.exists() and json.loads(finished.read_text(encoding='utf-8')).get('signature')==signature:
        print('resume:',name,flush=True);return
    verify_split(train,val,test)
    split=pd.concat([f[['id','cluster_id']].assign(role=r) for f,r in [(train,'train'),(val,'validation'),(test,'test')]])
    split.to_csv(directory/'split.csv',index=False)
    print('RUN',name,'train/val/test',len(train),len(val),len(test),flush=True)
    demo=name=='demo'
    if kind=='roberta':vm,tm,meta=torch_fit(train,val,test,mode,seed,args.base,str(ROOT/'models/roberta_dual_head'),args.lrs,args.epochs,ROOT/'models/v2' if demo else None)
    else:vm,tm,meta=classical(train,val,test,kind,mode,seed)
    yv=np.stack([(val.source=='ai').astype(int),(val.intent=='poisoned').astype(int)],1)
    single=mode=='source_control'
    temps=[fit_temperature(vm[:,k],yv[:,k]) for k in range(2)]
    pv=expit(vm/temps);pt=expit(tm/temps)
    cutoff=ai_threshold(pv[:,0],yv[:,0],args.fpr)
    cv=confidence(pv[:,0],pv[:,1],cutoff,single)
    err=(pv[:,0]>=cutoff)!=yv[:,0]
    if not single:err=err|((pv[:,1]>=.5)!=yv[:,1])
    reject,curve=rejection_threshold(cv,err,args.risk)
    pd.DataFrame(curve).to_csv(directory/'validation_risk_coverage.csv',index=False)
    rules_val=np.array([detect(t)['risk_score']>=25 or any(x.get('tier')=='HIGH' for x in detect(t)['evidence_tags']) for t in val.text])
    # Deployment choice is made on validation; outer tests remain comparative evidence.
    base_f1=f1_score(yv[:,1],pv[:,1]>=.5,average='macro',zero_division=0)
    fusion_f1=f1_score(yv[:,1],(pv[:,1]>=.5)|rules_val,average='macro',zero_division=0)
    fused_errors=((pv[:,0]>=cutoff)!=yv[:,0])|(((pv[:,1]>=.5)|rules_val)!=yv[:,1])
    fused_reject,fused_curve=rejection_threshold(cv,fused_errors,args.risk)
    pd.DataFrame(fused_curve).to_csv(directory/'validation_fused_risk_coverage.csv',index=False)
    policy={'source_threshold':cutoff,'abstain_threshold':reject,'source_temperature':temps[0],'intent_temperature':temps[1],
      'confidence_definition':'source chosen-label probability' if single else 'min(source chosen-label probability, intent max probability)',
      'target_validation_fpr':args.fpr,'target_validation_joint_error':args.risk,'fusion_enabled':bool(fusion_f1>base_f1),
      'selection_data':'inner validation only','empirical_targets_not_guarantees':True,'data_signature':signature}
    policy['model_only_abstain_threshold']=reject
    policy['model_plus_rules_abstain_threshold']=fused_reject
    if policy['fusion_enabled'] and not single:policy['abstain_threshold']=fused_reject
    dump(directory/'policy.json',policy);dump(directory/'training.json',meta)
    val[['id','source','intent','quadrant']].assign(source_margin=vm[:,0],intent_margin=vm[:,1],p_ai=pv[:,0],p_poisoned=pv[:,1]).to_csv(directory/'validation_predictions.csv',index=False)
    if demo:
        import torch
        path=ROOT/'models/v2/model_bundle.pt';bundle=torch.load(path,map_location='cpu',weights_only=False)
        bundle.update(source_temperature=temps[0],intent_temperature=temps[1],policy=policy)
        torch.save(bundle,path);dump(ROOT/'models/v2/policy.json',policy)
        import shutil
        shutil.copy2(DATA/'brand_lexicon.txt',ROOT/'models/v2/brand_lexicon.txt')
        dump(finished,{'signature':signature,'note':'demonstration model; no reported evaluation score; held-out inner validation retained'})
        return
    pred_s=pt[:,0]>=cutoff;pred_i=pt[:,1]>=.5
    conf=confidence(pt[:,0],pt[:,1],cutoff,single);accept=conf>=reject
    rule=np.array([detect(t)['risk_score']>=25 or any(x.get('tier')=='HIGH' for x in detect(t)['evidence_tags']) for t in test.text])
    columns=['id','source','intent','quadrant','generator','domain','cluster_id']
    preds=test[columns].copy().assign(source_margin=tm[:,0],intent_margin=tm[:,1],p_ai=pt[:,0],p_poisoned=pt[:,1],
       source_pred=pred_s,intent_pred=pred_i,confidence=conf,accepted=accept,rule_rescue=rule,source_threshold=cutoff,abstain_threshold=reject)
    preds.to_csv(directory/'predictions.csv',index=False)
    report={'signature':signature,'model_only':evaluate_predictions(test,pred_s,pred_i,accept),
            'model_plus_rules':evaluate_predictions(test,pred_s,pred_i|rule,conf>=fused_reject),'single_source_control':single}
    if single:
        report={'signature':signature,'single_source_control':True,'q3_as_ai':report['model_only']['q3_as_ai'],
                'human_false_positive':report['model_only']['human_false_positive'],'ai_detection':report['model_only']['ai_detection'],
                'note':'intent head untrained and not evaluated as a model'}
    dump(finished,report)

def main():
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--epochs',type=int,default=8)
    p.add_argument('--lrs',type=float,nargs='+',default=[1e-5,2e-5]);p.add_argument('--fpr',type=float,default=.05);p.add_argument('--risk',type=float,default=.05)
    p.add_argument('--stage',choices=['baselines','roberta','logo','demo','all'],default='all');args=p.parse_args()
    df=pd.read_csv(DATA/'clustered.csv').fillna('')
    assert not set(df.generator)&{'glm','glm-5','grok'}
    assert df.id.is_unique and df.cluster_id.notna().all()
    protocol={'data_sha256':digest(DATA/'clustered.csv'),'brand_sha256':digest(DATA/'brand_lexicon.txt'),
      'seed':SEED,'epochs':args.epochs,'lrs':args.lrs,'fpr':args.fpr,'risk':args.risk,'base':args.base,
      'outer':'StratifiedGroupKFold(5), source x intent, cluster groups','inner':'StratifiedGroupKFold(5), first valid fold',
      'main_model':'weighted dual-head preregistered; alternatives comparative','demo':'weighted; no outer-test selection',
      'rule_hash':digest(ROOT/'backend/rule_engine.py'),'code_sha256':digest(__file__),
      'calibration_note':'same inner validation used for early stop, tuning, temperature and thresholds; outer test isolated; internal selection optimism possible'}
    signature=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.stage=='demo' and (OUT/'protocol.json').exists():
        dump(OUT/'demo_protocol.json',protocol)
        prior=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
        for key in ['data_sha256','brand_sha256','seed','epochs','lrs','fpr','risk','base','rule_hash']:
            assert prior[key]==protocol[key],f'Demo protocol mismatch: {key}'
        signature=hashlib.sha256(json.dumps(prior,sort_keys=True).encode()).hexdigest()
    else:
        dump(OUT/'protocol.json',protocol)
    outer=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    splits=list(outer.split(df,df.quadrant,df.cluster_id))
    fold_assignment=[]
    for fold,(tr,te) in enumerate(splits,1):
        train,val=split_inner(df.iloc[tr],SEED+fold);test=df.iloc[te]
        fold_assignment.extend({'id':i,'fold':fold,'role':'test'} for i in test.id)
        if args.stage in ['baselines','all']:
            for kind in ['tfidf','stylometric']:run_one(f'{kind}/fold{fold}',train,val,test,kind,'weighted',args,signature,SEED+fold)
        if args.stage in ['roberta','all']:
            for mode in ['full','weighted','undersample','source_control']:run_one(f'roberta_{mode}/fold{fold}',train,val,test,'roberta',mode,args,signature,SEED+fold)
    pd.DataFrame(fold_assignment).to_csv(OUT/'outer_folds.csv',index=False)
    if args.stage in ['logo','all']:
        # Human test clusters shared across LOGO folds; never pooled as independent repeats.
        human=df[df.source=='human'];htr,hte=next(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(human,human.quadrant,human.cluster_id))
        htest=human.iloc[hte]
        for gen in sorted(df.loc[df.source=='ai','generator'].unique()):
            test=pd.concat([df[df.generator==gen],htest]).drop_duplicates('id')
            remaining=df[~df.cluster_id.isin(test.cluster_id)].copy()
            train,val=split_inner(remaining,SEED)
            for kind in ['tfidf','stylometric','roberta']:run_one(f'logo_{kind}/{gen}',train,val,test,kind,'weighted',args,signature)
    if args.stage in ['demo','all']:
        train,val=split_inner(df,SEED)
        run_one('demo',train,val,df.iloc[:0],'roberta','weighted',args,signature)

if __name__=='__main__':main()
