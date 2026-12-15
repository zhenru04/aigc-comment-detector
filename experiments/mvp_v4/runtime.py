"""One model load; intent disposition independent of source abstention."""
from common import *
from scipy.special import expit
from rule_engine import detect
from preprocessing_v3 import mask_brands
import joblib,time

class Runtime:
    def __init__(self):
        if not (OUT/'deployment/selection.json').exists():raise RuntimeError('演示策略尚未准备完成')
        import torch
        from transformers import AutoTokenizer
        from model_def import DualHeadRobertaClassifier
        self.torch=torch;torch.set_num_threads(4)
        self.deployment=read(OUT/'deployment/selection.json');self.modeldir=ROOT/self.deployment['model_dir'];self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        bundle=torch.load(self.modeldir/'model_bundle.pt',map_location='cpu',weights_only=False)
        self.model=DualHeadRobertaClassifier(str(self.modeldir),pretrained=False)
        self.model.load_state_dict(bundle['model_state_dict']);self.model.to(self.device).eval()
        self.tokenizer=AutoTokenizer.from_pretrained(str(self.modeldir),local_files_only=True)
        self.ts=float(bundle['source_temperature']);self.ti=float(bundle['intent_temperature'])
        self.policies=read(OUT/'deployment/policies.json')['policies']
        sys.path.insert(0,str(ROOT/'experiments/cascade_v1'))
        self.small=joblib.load(ROOT/'experiments/cascade_v1/tfidf_screener.joblib')
        assert self.small['preprocessing_sha256']==sha(self.modeldir/'brand_policy.json')
        self.calls=0

    def predict(self,text,policy_id,mode='full'):
        if policy_id not in self.policies:raise ValueError('请选择演示策略；尚未锁定生产默认门槛')
        if mode not in ['full','cascade']:raise ValueError('mode must be full or cascade')
        if not isinstance(text,str) or not text.strip():raise ValueError('请输入非空评论')
        if len(text)>20000:raise ValueError('单条评论最多20000字符')
        start=time.perf_counter();pol=self.policies[policy_id]
        norm=mask_brands(text,self.modeldir/'brand_policy.json');rules=detect(norm)
        hit=bool(rules['risk_score']>=25 or any(t['tier']=='HIGH' for t in rules['evidence_tags']))
        effective=hit and pol['rules_enabled'];fast=False;smallp=None;ps=None
        if mode=='cascade':
            margin=float(self.small['intent_model'].decision_function(self.small['vectorizer'].transform([norm]))[0])
            smallp=float(expit(margin/self.small['temperature']))
            fast=smallp<pol['fast_threshold'] and not effective
        if fast:
            action='auto_pass';source='not_assessed';pi=smallp;stage='tfidf'
        else:
            self.calls+=1;t=self.torch
            enc=self.tokenizer(norm,return_tensors='pt',max_length=256,truncation=True,padding=True)
            with t.inference_mode(),t.autocast(device_type=self.device.type,dtype=t.bfloat16,enabled=self.device.type=='cuda'):
                s,i=self.model(**{k:v.to(self.device) for k,v in enc.items()})
            sm=float((s[0,0]-s[0,1]).float().cpu());im=float((i[0,1]-i[0,0]).float().cpu())
            ps=float(expit(sm/self.ts));pi=float(expit(im/self.ti));stage='roberta'
            source=str(source_labels([ps],pol)[0]);action=str(intent_actions([pi],pol,[effective])[0])
        intent={'auto_pass':'clean','auto_flag':'suspected_risk','manual_review':'uncertain'}[action]
        manual=action=='manual_review';quad=None
        if not manual and source in ['ai','human']:
            quad={('ai','auto_flag'):'Q1',('ai','auto_pass'):'Q2',('human','auto_flag'):'Q3',('human','auto_pass'):'Q4'}[(source,action)]
        reason='规则将原本自动通过的评论升级为待复核' if manual and effective and pi<pol['tau_clean'] else ('意图分数处于人工复核区间' if manual else ('轻量初筛自动通过，来源未评估' if fast else '意图达到所选策略的自动处理门槛'))
        return {'decision':action,'processing_status':'pending_human' if manual else 'completed_automatically',
          'destination':'manual_queue' if manual else 'completed_results','needs_human_review':manual,'abstain':manual,
          'source':{'label':source,'probability_ai':ps},'intent':{'label':intent,'probability_poisoned':pi},
          'quadrant':quad,'reason':reason,'rule_triggered':hit,'rules_enabled':pol['rules_enabled'],
          'evidence_tags':{'text_observable':rules['evidence_tags']},'rule_risk_score':rules['risk_score'],
          'stage':stage,'roberta_called':not fast,'tfidf_probability':smallp,'policy_id':policy_id,'mode':mode,
          'enforcement_action':None,'seconds':time.perf_counter()-start,'model_version':self.deployment['model_version'],
          'policy_targets':{'alpha':pol['alpha'],'beta':pol['beta'],'meaning':'inner empirical targets, not promised deployment error rates'}}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--text',required=True);p.add_argument('--policy',required=True);p.add_argument('--mode',default='full',choices=['full','cascade']);a=p.parse_args()
    print(json.dumps(Runtime().predict(a.text,a.policy,a.mode),ensure_ascii=False,indent=2))
