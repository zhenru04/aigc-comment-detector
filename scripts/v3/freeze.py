"""Write-once preregistration before model fitting; capture preservation evidence."""
import sys,json,hashlib,shutil
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/v3'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def main():
    target=OUT/'protocol_v3.json';assert not target.exists(),'Protocol immutable after freeze'
    gov=json.loads((ROOT/'data/governance_v3/manifest.json').read_text());old=json.loads((ROOT/'results/v2/protocol.json').read_text())
    files=['scripts/v3/experiment.py','scripts/v3/govern.py','backend/preprocessing_v3.py','scripts/experiment_v2.py','scripts/govern_v2.py','backend/model_def.py','backend/rule_engine.py','scripts/stylometric_features_v2.py']
    p={'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'version':'v3','evaluation_label':'同一批数据复用，属于开发评估',
       'base':old['base'],'seed':42,'lrs':[1e-5,2e-5],'max_epochs':12,'early_stop_patience':2,'early_stop_min_delta':1e-5,
       'architecture':'original pretrained base; last two encoder layers + heads; batch 16, max tokens 256, dropout .3, AdamW decay .01',
       'loss':'unchanged: .5 source CE + .5 intent CE; inverse frequency per head for weighted; source-only control retains v2 sampling and unweighted source CE',
       'methods':['roberta_weighted','tfidf','roberta_source_control'],'no_rerun':['undersample','stylometric','LOGO'],
       'bugfix_policy':'adopt explicit-brand fix regardless of score direction; no data acquisition, error-based deletion or relabeling',
       'brand_policy':'data/governance_v3/brand_policy.json','brand_audit':'data/governance_v3/brand_audit.csv',
       'data_sha256':gov['data_sha256'],'brand_policy_sha256':gov['brand_policy_sha256'],'fold_sha256':gov['fold_sha256'],
       'outer':'preserve v2 assignments; union old/new clusters; majority-fold assignment minimizes moves; ties smallest fold',
       'inner':'StratifiedGroupKFold(3, shuffle=True, seed=42+outerfold). For each held-out calibration fold, remaining pool split grouped 5-way to retain first valid early-stop fold (~20%); calibration fold never used for early stop or LR selection. TFIDF uses full remaining pool.',
       'calibration':'pooled cross-fitted logits covering EVERY outer-training row exactly once; one temperature per trained head; temperatures and thresholds use same pooled OOF; remaining selection optimism acknowledged',
       'thresholds':{'source':'smallest score cutoff with empirical human FPR <= .05, no interpolation; all ties respected','rejection':'highest coverage with accepted error <= .05; source-only error for control, joint error for dual; infeasible => reject all','targets_are_product_parameters':True},
       'final_refit':'fresh base on all outer training rows; LR majority of three inner choices (larger LR breaks tie), epoch rounded median best_epoch of inner fits selecting that LR; preserve 12-epoch scheduler horizon. No outer-test selection. Early stopping only inner fits; refit budget fixed from them.',
       'calibration_transfer_limit':'OOF logits from smaller training sets; final refit score distribution can shift; no promised test FPR bound',
       'rules':'unchanged; evaluate both modes; enable demo fusion only if pooled calibration intent macro F1 strictly improves; no source-only intent fusion',
       'demo':'retain v2 heldout IDs, expand to whole conservative v3 groups; remaining pool uses same crossfit+refit; holdout predictions audit-only, no reported CV score',
       'time_reporting':'per inner fit and final refit wall clock + per epoch train/validation seconds; incremental inner3-fold cost vs saved v2 per-epoch totals explicitly non-identical workloads',
       'reference':'https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html',
       'code_hashes':{x:sha(ROOT/x) for x in files}}
    preserved={}
    for folder in ['data/raw','data/processed','data/governance_v2','results/v2','models/v2']:
        for f in (ROOT/folder).rglob('*'):
            if f.is_file():preserved[str(f.relative_to(ROOT)).replace('\\','/')]=sha(f)
    for f in (ROOT/'backend').glob('*.py'):
        dest=OUT/'code_before'/f.name;dest.parent.mkdir(exist_ok=True);shutil.copy2(f,dest)
    (OUT/'preserved_inputs.json').write_text(json.dumps(preserved,indent=2,ensure_ascii=False),encoding='utf-8')
    target.write_text(json.dumps(p,indent=2,ensure_ascii=False),encoding='utf-8');print('Protocol frozen before training',flush=True)
if __name__=='__main__':main()
