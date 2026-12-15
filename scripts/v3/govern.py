"""Versioned correction; never changes old data, labels or filters from prediction errors."""
import os,sys,json,re,time,unicodedata,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'backend'),str(ROOT/'scripts')]
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
os.environ.setdefault('HF_HUB_OFFLINE','1')
import pandas as pd,numpy as np
from opencc import OpenCC
from govern_v2 import DSU,redact,sha,save_json
from preprocessing import mask_brands as mask_old
from preprocessing_v3 import mask_brands,term_pattern

OUT=ROOT/'data/governance_v3'
DISTINCT=set('EIOM HP LaMer Medipeel OSM acer eaoron ipsa lamer lumeme torriden 三星 优色林 兰蔻 养生堂 初辑 天露芬 孔凤春 敷尔佳 欧莱雅 欧诗漫 海蓝之谜 珀莱雅 理肤泉 科颜氏 赫莲娜 雅诗兰黛 雪肌精'.split())|{'Olive Young','Quality First','fan beauty'}

def main():
    assert not (OUT/'manifest.json').exists(),'Frozen v3 already exists; do not replace'
    OUT.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
    old=ROOT/'data/governance_v2'; raw_path=ROOT/'data/processed/cleaned_data.csv'
    raw=pd.read_csv(raw_path).fillna('');df=raw[~raw.generator.str.lower().isin(['glm','glm-5','grok'])].copy().reset_index(drop=True)
    entries=[]
    for w in (old/'brand_lexicon.txt').read_text(encoding='utf-8').splitlines():
        mode='single_explicit' if len(w)==1 else ('distinct_spelling' if w in DISTINCT or w=='某品牌' else 'context_explicit')
        entries.append({'term':w,'mode':mode,'review':'agent linguistic review of complete v2 vocabulary; not selected by model results',
            'reason':{'single_explicit':'single Chinese character also ordinary language; require quotes or explicit Whoo spelling',
            'context_explicit':'potential common/poetic phrase; require exact quoted name or immediate product/brand suffix',
            'distinct_spelling':'distinct proper-name spelling; Latin alphanumeric boundaries tightened'}[mode]})
    spec={'version':'brand_mask_v3','entries':entries,'normalization':'NFKC; longest alternatives first; case-insensitive',
          'ambiguity_policy':'explicit quoted token or immediate product suffix; never force ordinary words into a brand dictionary'}
    save_json(OUT/'brand_policy.json',spec)
    (OUT/'brand_lexicon.txt').write_text('\n'.join(x['term'] for x in entries)+'\n',encoding='utf-8')
    audits=[];texts=df.text.map(lambda t:unicodedata.normalize('NFKC',t))
    for entry in entries:
        w=entry['term'];oldp=re.escape(w)
        if w.isascii():oldp=r'(?<![A-Za-z])'+oldp+r'(?![A-Za-z])'
        op=re.compile(oldp,re.I);np_=re.compile(term_pattern(w,entry['mode']),re.I)
        hit_old=texts.map(lambda t:bool(op.search(t)));hit_new=texts.map(lambda t:bool(np_.search(t)))
        changed=texts.map(lambda t:op.sub('[品牌]',t)!=np_.sub('[品牌]',t))
        record=dict(entry)
        for src in ['ai','human']:
            mask=df.source==src
            record[src+'_old_hit_rows']=int((hit_old&mask).sum());record[src+'_new_hit_rows']=int((hit_new&mask).sum())
            record[src+'_changed_rows']=int((changed&mask).sum());record[src+'_sample_ids']=';'.join(df.loc[changed&mask,'id'].head(5))
        audits.append(record)
    pd.DataFrame(audits).to_csv(OUT/'brand_audit.csv',index=False,encoding='utf-8-sig')
    prev=pd.read_csv(old/'clustered.csv').set_index('id');changes=[]
    for i,row in df.iterrows():
        txt=redact(row.text)[0] if row.source=='human' else row.text
        new=mask_brands(txt,OUT/'brand_policy.json');oldtext=mask_old(txt,old/'brand_lexicon.txt')
        changes.append({'id':row.id,'source':row.source,'text_changed':new!=oldtext})
        df.at[i,'text']=new
        for col in ['domain','label_status','model_version','generation_channel','generation_date','generation_batch']:
            df.at[i,col]=prev.loc[row.id,col]
    pd.DataFrame(changes).to_csv(OUT/'changed_rows.csv',index=False)
    df.to_csv(OUT/'governed_full.csv',index=False,encoding='utf-8-sig')
    conv=OpenCC('t2s');norm=lambda t:''.join(c for c in conv.convert(unicodedata.normalize('NFKC',t)) if unicodedata.category(c)[0] in 'LN')
    df['normalized']=df.text.map(norm);dups=[];conflicts=[]
    for _,g in df.groupby('normalized',sort=False):
        if len(g)>1:
            conflict=len(g[['source','intent']].drop_duplicates())>1
            if conflict:conflicts.extend(g.id)
            dups.extend({'id':r.id,'representative_id':g.iloc[0].id,'conflict':conflict} for r in g.iloc[1:].itertuples())
    pd.DataFrame(dups,columns=['id','representative_id','conflict']).to_csv(OUT/'exact_duplicates.csv',index=False)
    pd.DataFrame({'id':conflicts}).to_csv(OUT/'label_conflicts.csv',index=False)
    df=df[~df.id.isin(conflicts)].drop_duplicates('normalized').reset_index(drop=True)
    import torch
    from transformers import AutoModel,AutoTokenizer
    cache=ROOT/'.cache-v2/huggingface/hub/models--BAAI--bge-small-zh-v1.5/snapshots'
    embpath=next(cache.iterdir());tok=AutoTokenizer.from_pretrained(str(embpath),local_files_only=True)
    device='cuda' if torch.cuda.is_available() else 'cpu';model=AutoModel.from_pretrained(str(embpath),local_files_only=True).to(device).eval()
    vectors=[]
    print('v3 embedding',len(df),device,flush=True)
    with torch.inference_mode():
        for startrow in range(0,len(df),32):
            batch=tok(df.text.iloc[startrow:startrow+32].tolist(),padding=True,truncation=True,max_length=512,return_tensors='pt').to(device)
            vectors.append(torch.nn.functional.normalize(model(**batch).last_hidden_state[:,0],dim=1).cpu().numpy())
    emb=np.concatenate(vectors);np.save(OUT/'embeddings.npy',emb);cos=emb@emb.T
    del model
    if device=='cuda':torch.cuda.empty_cache()
    grams=[set(t[i:i+3] for i in range(max(1,len(t)-2))) for t in df.normalized];dsu=DSU(len(df));pairs=[]
    for i in range(len(df)):
        for j in range(i+1,len(df)):
            u=grams[i]|grams[j];jac=len(grams[i]&grams[j])/len(u) if u else 1.
            if jac>=.7 or cos[i,j]>=.9:
                dsu.union(i,j);pairs.append({'id_a':df.id[i],'id_b':df.id[j],'jaccard':jac,'cosine':float(cos[i,j])})
    pd.DataFrame(pairs).to_csv(OUT/'similar_pairs.csv',index=False)
    df['semantic_cluster_id']=[f'v3c{dsu.find(i):05d}' for i in range(len(df))]
    # Retain old group relationships conservatively; new links may merge old groups.
    splitdsu=DSU(len(df))
    for col in [df.semantic_cluster_id,df.id.map(prev.cluster_id)]:
        for inds in df.groupby(col).groups.values():
            inds=list(inds)
            for j in inds[1:]:splitdsu.union(inds[0],j)
    df['cluster_id']=[f'v3g{splitdsu.find(i):05d}' for i in range(len(df))]
    oldfold=pd.read_csv(ROOT/'results/v2/outer_folds.csv').set_index('id').fold
    df['old_fold']=df.id.map(oldfold)
    assignment={g:int(a.old_fold.value_counts().sort_index().idxmax()) for g,a in df.groupby('cluster_id')}
    df['fold']=df.cluster_id.map(assignment)
    df[['id','old_fold','fold','cluster_id','semantic_cluster_id']].to_csv(OUT/'outer_folds.csv',index=False)
    df.drop(columns=['normalized','old_fold','fold']).to_csv(OUT/'clustered.csv',index=False,encoding='utf-8-sig')
    oldpairs=set(tuple(sorted((a.id_a,a.id_b))) for a in pd.read_csv(old/'similar_pairs.csv').query('linked').itertuples())
    newpairs=set(tuple(sorted((a['id_a'],a['id_b']))) for a in pairs)
    manifest={'version':'v3','raw_input_n':len(raw),'filtered_n':len(changes),'deduplicated_n':len(df),'exact_removed':len(dups),'conflict_quarantined':len(conflicts),
      'quadrants':df.quadrant.value_counts().to_dict(),'generators':df.generator.value_counts().to_dict(),
      'brand_changed_rows':pd.DataFrame(changes).query('text_changed').source.value_counts().to_dict(),
      'old_clusters':int(prev.cluster_id.nunique()),'semantic_clusters':int(df.semantic_cluster_id.nunique()),'conservative_split_clusters':int(df.cluster_id.nunique()),
      'linked_pairs_added':len(newpairs-oldpairs),'linked_pairs_removed':len(oldpairs-newpairs),
      'outer_fold_moved_rows':int((df.fold!=df.old_fold).sum()),'outer_fold_counts':df.fold.value_counts().sort_index().to_dict(),
      'split_policy':'union old and new grouping, majority previous fold per connected component; smallest fold breaks ties; minimizes moved samples per component',
      'input_sha256':sha(raw_path),'data_sha256':sha(OUT/'clustered.csv'),'brand_policy_sha256':sha(OUT/'brand_policy.json'),
      'fold_sha256':sha(OUT/'outer_folds.csv'),'embedding_revision':embpath.name,'governance_seconds':time.perf_counter()-start,'frozen':True,
      'labels':'retained original; no selection by outer errors; no new data','thresholds':{'jaccard':.7,'cosine':.9}}
    save_json(OUT/'manifest.json',manifest);print(json.dumps(manifest,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
