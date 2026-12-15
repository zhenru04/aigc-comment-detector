"""A/C: frozen policy grid on saved scores; no fitting or outer-threshold tuning."""
from common import *
from rule_engine import detect

def guard(t):
    r=detect(t);return r['risk_score']>=25 or any(x['tier']=='HIGH' for x in r['evidence_tags'])
def fast_gate(p,y,forced):
    eligible=np.asarray(y,dtype=bool)&~np.asarray(forced,dtype=bool)
    return min(.5,float(np.min(np.asarray(p)[eligible]))) if eligible.any() else .5

def evaluate(model_dir,name):
    protocol=freeze();dest=OUT/'policies'/name;dest.mkdir(parents=True,exist_ok=True)
    data=csv(ROOT/'data/governance_v3/clustered.csv').set_index('id');guards=data.text.map(guard)
    rows=[];policies=[]
    for fold in range(1,6):
        base=Path(model_dir)/f'fold{fold}';cal=csv(base/'calibration_predictions.csv');test=csv(base/'predictions.csv')
        small=ROOT/f'results/v3/tfidf/fold{fold}'
        tc=csv(small/'calibration_predictions.csv').set_index('id');tt=csv(small/'predictions.csv').set_index('id')
        assert set(cal.id)==set(tc.index) and set(test.id)==set(tt.index)
        pc=cal.p_poisoned.to_numpy();pt=test.p_poisoned.to_numpy();yc=cal.intent.eq('poisoned').to_numpy()
        has_source=cal.p_ai.notna().all()
        source=select_source(cal.p_ai,cal.source.eq('ai')) if has_source else {}
        source_out=source_labels(test.p_ai,source) if has_source else np.full(len(test),'not_assessed')
        for rules_on in [False,True]:
            gc=cal.id.map(guards).to_numpy() if rules_on else np.zeros(len(cal),dtype=bool)
            gt=test.id.map(guards).to_numpy() if rules_on else np.zeros(len(test),dtype=bool)
            threshold=fast_gate(tc.loc[cal.id,'p_poisoned'],yc,gc)
            fc=(tc.loc[cal.id,'p_poisoned'].to_numpy()<threshold)&~gc
            ft=(tt.loc[test.id,'p_poisoned'].to_numpy()<threshold)&~gt
            assert not (fc&yc).any()
            for alpha in protocol['alpha_grid']:
                for beta in protocol['beta_grid']:
                    policy=select_intent(pc,yc,alpha,beta)
                    ac=intent_actions(pc,policy,gc);at=intent_actions(pt,policy,gt)
                    cc=np.where(fc,'auto_pass',ac)
                    for aa in [ac,cc]:
                        assert np.mean(aa[yc]=='auto_pass')<=alpha+1e-12
                        assert np.mean(aa[~yc]=='auto_flag')<=beta+1e-12
                    policies.append({'fold':fold,'rules':rules_on,**policy,**source,'fast_threshold':threshold,
                      'inner_n':len(cal),'inner_fast_n':int(fc.sum()),'inner_fast_risk':int((fc&yc).sum())})
                    for mode in ['full','cascade']:
                        fast=ft if mode=='cascade' else np.zeros(len(test),dtype=bool)
                        actions=np.where(fast,'auto_pass',at);src=np.where(fast,'not_assessed',source_out)
                        r=test[['id','source','intent','quadrant','generator','domain']].copy()
                        r['fold']=fold;r['alpha']=alpha;r['beta']=beta;r['rules']=rules_on;r['mode']=mode
                        r['action']=actions;r['source_output']=src;r['roberta_called']=~fast;r['fast_pass']=fast
                        rows.append(r)
    allrows=pd.concat(rows,ignore_index=True);allrows.to_csv(dest/'actions.csv',index=False)
    results=[]
    for key,g in allrows.groupby(['alpha','beta','rules','mode']):
        a,b,r,mode=key;assert len(g)==1711 and g.id.is_unique
        metrics=action_metrics(g,g.action,g.source_output,g.roberta_called)
        metrics['fast_by_class']={q:{'n':len(x),'fast':int(x.fast_pass.sum())} for q,x in g.groupby('quadrant')}
        results.append({'alpha':a,'beta':b,'rules':bool(r),'mode':mode,**metrics})
    dump(dest/'policies.json',policies);dump(dest/'metrics.json',results)
    flat=[]
    for r in results:
        flat.append({k:r[k] for k in ['alpha','beta','rules','mode','n','manual_n','roberta_calls']}|{
          'L_n':r['L']['events'],'L':r['L']['rate'],'F_n':r['F']['events'],'F':r['F']['rate'],
          'human_risk_pass':r['human_risk']['pass'],'human_risk_review':r['human_risk']['review'],
          'human_normal_flag':r['human_normal']['flag'],'human_normal_review':r['human_normal']['review'],
          'source_evaluated':r['source']['evaluated'],'source_decided':r['source']['decided']})
    pd.DataFrame(flat).to_csv(dest/'grid.csv',index=False)
    print('policy evaluation complete',name,len(results),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--model-dir',default=str(ROOT/'results/v3/roberta_weighted'));p.add_argument('--name',default='v3_dual');a=p.parse_args()
    evaluate(a.model_dir,a.name)
