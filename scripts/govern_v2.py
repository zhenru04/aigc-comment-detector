"""Reproducible local-only governance, exact pairwise deduplication and audits."""
from __future__ import annotations
import os, sys, json, re, hashlib, unicodedata, argparse
from pathlib import Path
from collections import Counter
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'backend'))
import numpy as np
import pandas as pd
from opencc import OpenCC
from preprocessing import mask_brands

OUT = ROOT/'data/governance_v2'
SEED = 42
# Selected from corpus contexts, not from labels or model performance.
BRANDS = '''某品牌 某某品牌 某牌 月光白 肌底研究所 花漾 雪润坊 樱之泉 极简研理 微光森林 素颜本草 蓝海之源 植萃实验室 金致传说 星河漫步 纯净之境 繁花秘境 烈日克星 极光森林 实证研选 蜜桃派对 屏障卫士 雪域冰泉 纤羽之光 月华初上 水润密码 糖果工厂 星钻之约 东方草本 深海珍珠 极度平衡 云汐之梦 晨曦微露 幻影流沙 灵感花园 风之呼吸 天鹅湖 梦幻气泡 清晨阳光 蓝调魅力 沁心泉 流光溢彩 时光胶囊 屏蔽卫士 幻彩霓虹 云端漫步 晨曦微醺 初雪集 时光谜题 岚萃 清衡 曜光 安肤 云肌 凝时 净衡 素妍 轻皙 臻护 谷雨 敷尔佳 欧诗漫 OSM eaoron Medipeel EIOM 天露芬 雅诗兰黛 lamer 海蓝之谜 赫莲娜 理肤泉 兰蔻 torriden lumeme lumene 养生堂 ipsa 欧莱雅 孔凤春 优色林 初辑 珀莱雅 科颜氏 玉兰油 百雀羚 薇诺娜 自然堂 润百颜 夸迪 修丽可 倩碧 资生堂 雪花秀 悦木之源 丝塔芙 适乐肤 芙丽芳丝 黛珂 韩束 韩后 欧珀莱 肌研 理然 清扬 完美日记 花西子 香奈儿 迪奥 欧舒丹 雅漾 欧缇丽 娇韵诗 娇兰 佰草集 相宜本草 丸美 美加净 安热沙 碧柔 可复美 可丽金 大宝 妮维雅 兰芝 后 苏秘 雪肌精 HBN SK-II SKII OLAY CeraVe Cetaphil LaMer Kiehl's L'Oreal EsteeLauder HP acer 联想 华硕 惠普 戴尔 宏碁 神舟 索尼 三星 苹果 华为 小米'''.split()
BRANDS += ['Quality First', 'Olive Young', 'fan beauty', 'Swan Lake', 'Pure Spring', 'Pure Realm']

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save_json(path, value): Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def csv(rows, name): pd.DataFrame(rows).to_csv(OUT/name,index=False,encoding='utf-8-sig')

PRIVACY = {
 '链接': r'(?:https?://|www\.)[^\s，。！？<>]+',
 '手机号': r'(?<!\d)(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)',
 '订单号': r'(?:订单号|订单编号|交易单号)\s*[:：]?\s*[A-Za-z0-9-]{6,}',
 '用户': r'(?:@[^\s，。！!？?：:、]{1,40}|(?:用户名|昵称|用户ID)\s*[:：]\s*[^\s，。！!？?]{1,40})',
 '地址': r'(?:收货地址|联系地址|住址)\s*[:：]\s*[^\n，。；]{4,100}',
}

def redact(text):
    hits={}
    for kind, pattern in PRIVACY.items():
        text,n=re.subn(pattern, '['+kind+']', text)
        hits[kind]=n
    return text,hits

class DSU:
    def __init__(self,n): self.p=list(range(n))
    def find(self,x):
        while self.p[x]!=x:
            self.p[x]=self.p[self.p[x]]; x=self.p[x]
        return x
    def union(self,a,b):
        a,b=self.find(a),self.find(b)
        self.p[max(a,b)]=min(a,b)

def proportional_sample(df,n,seed=SEED):
    if n>=len(df): return df.copy()
    counts=df.groupby('generator').size().sort_index()
    quotas=counts*n/len(df); sizes=np.floor(quotas).astype(int)
    for g in (quotas-sizes).sort_values(ascending=False,kind='stable').index[:n-int(sizes.sum())]: sizes[g]+=1
    return pd.concat([df[df.generator==g].sample(n=int(sizes[g]),random_state=seed) for g in sizes.index])

def main():
    p=argparse.ArgumentParser(); p.add_argument('--embedding-model',default='BAAI/bge-small-zh-v1.5'); args=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    raw=ROOT/'data/processed/cleaned_data.csv'
    df=pd.read_csv(raw).fillna(''); original=df.copy()
    df=df[~df.generator.str.lower().isin(['glm','glm-5','grok'])].copy()
    vocab=[w for w in BRANDS if any(re.search(re.escape(w),t,re.I) for t in df.text)]
    (OUT/'brand_lexicon.txt').write_text('\n'.join(sorted(set(vocab)))+'\n',encoding='utf-8')
    csv([{'brand':w,'ai_rows':sum(bool(re.search(re.escape(w),t,re.I)) for t in df[df.source=='ai'].text),
          'human_rows':sum(bool(re.search(re.escape(w),t,re.I)) for t in df[df.source=='human'].text),
          'review':'agent_context_review; user_review_not_performed'} for w in sorted(set(vocab))],'brand_audit.csv')
    review=[]; privacy=[]
    for idx,row in df.iterrows():
        txt=row.text
        if row.source=='human':
            txt,hits=redact(txt)
            privacy.append({'id':row.id,**hits})
            meta=json.loads(row.metadata or '{}')
            non_skin=bool(re.search(r'酒店|房间|早餐|大床|住宿|住一|住了|门童|前台|招待所|笔记本|电脑|主板|键盘|硬盘|CPU|USB|屏幕|显卡|本本|这本书|本书|套书|出版社|书里|作者',txt,re.I))
            skin=bool(re.search(r'面膜|面霜|精华|皮肤|肤质|护肤|补水|保湿|乳液|防晒|洗面|洁面|爽肤|控油|泛红',txt))
            domain='non_skincare' if non_skin else ('skincare' if skin else 'uncertain')
            issues=[]
            if non_skin: issues.append('明确非护肤语境；保留并单列分层指标')
            if meta.get('dataset')=='ChnSentiCorp': issues.append('公开数据集补充，非五平台手工采集')
            if row.intent=='poisoned': issues.append('操纵弱标签，无付费或组织行为证据，不升级为事实')
            if meta.get('label_confidence')=='疑似': issues.append('原标注疑似')
            if row.intent=='clean' and re.search(r'大家来买|无限回购|闭眼入|赶紧冲',txt): issues.append('正常标签含促销措辞，标签语义待核实')
            review.append({'id':row.id,'text':txt,'original_intent':row.intent,'domain':domain,
                           'provenance':meta.get('dataset','human_collected'),'issues':'；'.join(issues),
                           'decision':'retain_original_label','reviewer':'agent; no user annotation'})
            df.loc[idx,'domain']=domain
            df.loc[idx,'label_status']='weak_suspected' if row.intent=='poisoned' or meta.get('label_confidence')=='疑似' else 'original_unverified'
        else:
            df.loc[idx,'domain']='skincare_generated'
            df.loc[idx,'label_status']='prompt_derived_weak'
        df.loc[idx,'text']=mask_brands(txt)
        for key in ['model_version','generation_channel','generation_date','generation_batch']:
            df.loc[idx,key]='unknown_not_reconstructed'
    csv(review,'human_review.csv'); csv([r for r in review if r['issues']],'human_suspects.csv'); csv(privacy,'privacy_hits.csv')
    df.to_csv(OUT/'governed_full.csv',index=False,encoding='utf-8-sig')
    conv=OpenCC('t2s')
    norm=lambda t: ''.join(c for c in conv.convert(unicodedata.normalize('NFKC',t)) if unicodedata.category(c)[0] in 'LN')
    df['normalized']=df.text.map(norm)
    duplicate_rows=[]
    conflicts=[]
    for _,g in df.groupby('normalized',sort=False):
        if len(g)>1:
            conflict=g[['source','intent']].drop_duplicates().shape[0]>1
            for _,r in g.iloc[1:].iterrows(): duplicate_rows.append({'id':r.id,'representative_id':g.iloc[0].id,'label_conflict':conflict})
            if conflict: conflicts.extend(g.id.tolist())
    csv(duplicate_rows,'exact_duplicates.csv')
    # Conflicting exact duplicates must not silently acquire the first row's label.
    df=df[~df.id.isin(conflicts)].drop_duplicates('normalized',keep='first').reset_index(drop=True)
    csv([{'id':i,'reason':'identical_normalized_text_conflicting_labels'} for i in conflicts],'label_conflicts.csv')
    print('embedding',len(df),'texts',flush=True)
    import torch
    from transformers import AutoTokenizer,AutoModel
    device='cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer=AutoTokenizer.from_pretrained(args.embedding_model)
    model=AutoModel.from_pretrained(args.embedding_model).to(device).eval()
    vectors=[]
    with torch.inference_mode():
        for start in range(0,len(df),32):
            batch=tokenizer(df.text.iloc[start:start+32].tolist(),padding=True,truncation=True,max_length=512,return_tensors='pt').to(device)
            vec=model(**batch).last_hidden_state[:,0]
            vectors.append(torch.nn.functional.normalize(vec,p=2,dim=1).cpu().numpy())
    emb=np.concatenate(vectors); np.save(OUT/'embeddings.npy',emb)
    cos=emb@emb.T
    grams=[set(t[i:i+3] for i in range(max(1,len(t)-2))) for t in df.normalized]
    pairs=[]; dsu=DSU(len(df)); jacs=[]
    for i in range(len(df)):
        for j in range(i+1,len(df)):
            union=grams[i]|grams[j]; jac=len(grams[i]&grams[j])/len(union) if union else 1.0
            sim=float(cos[i,j])
            if jac>=0.7 or sim>=0.9: dsu.union(i,j)
            if jac>=0.6 or sim>=0.85:
                pairs.append({'i':i,'j':j,'id_a':df.id[i],'id_b':df.id[j],'jaccard':jac,'cosine':sim,
                              'cross_source':df.source[i]!=df.source[j], 'linked':jac>=0.7 or sim>=0.9})
    df['cluster_id']=[f'c{dsu.find(i):05d}' for i in range(len(df))]
    df.drop(columns='normalized').to_csv(OUT/'clustered.csv',index=False,encoding='utf-8-sig')
    csv(pairs,'similar_pairs.csv')
    sampled=[]
    for metric,threshold in [('jaccard',0.7),('cosine',0.9)]:
        for side in ['below','above']:
            pool=[r for r in pairs if (r[metric]>=threshold)==(side=='above')]
            pool=sorted(pool,key=lambda r:abs(r[metric]-threshold))[:150]
            rng=np.random.default_rng(SEED)
            for k in rng.choice(len(pool),min(30,len(pool)),replace=False):
                r=pool[int(k)]; sampled.append({**r,'metric':metric,'side':side,'text_a':df.text[r['i']],
                  'text_b':df.text[r['j']],'review_status':'automatic_candidate_not_user_reviewed'})
    csv(sampled,'threshold_samples.csv')
    sensitivity=[]
    for jt in [0.65,0.7,0.75]:
        for ct in [0.88,0.9,0.92]:
            d=DSU(len(df))
            for r in pairs:
                if r['jaccard']>=jt or r['cosine']>=ct:d.union(r['i'],r['j'])
            sizes=Counter(d.find(i) for i in range(len(df)))
            sensitivity.append({'jaccard':jt,'cosine':ct,'clusters':len(sizes),'largest_cluster':max(sizes.values())})
    csv(sensitivity,'threshold_sensitivity.csv')
    human=df[df.source=='human']; ai=df[df.source=='ai']
    balanced=pd.concat([human,proportional_sample(ai,len(human))]).drop(columns='normalized')
    balanced.to_csv(OUT/'balanced_descriptive_only.csv',index=False,encoding='utf-8-sig')
    dist=[]
    for g in sorted(original.generator.unique()):
        for stage,data in [('original',original),('filtered',pd.read_csv(OUT/'governed_full.csv')),('deduplicated',df)]:
            sub=data[data.generator==g]
            dist.append({'generator':g,'stage':stage,'n':len(sub),'poisoned':int((sub.intent=='poisoned').sum()),'clean':int((sub.intent=='clean').sum())})
    csv(dist,'generator_counts.csv')
    duplicate_rates=[]
    sizes=df.groupby('cluster_id').size()
    for g,sub in df.groupby('generator'):
        duplicate_rates.append({'generator':g,'n':len(sub),'in_near_duplicate_cluster':int((sub.cluster_id.map(sizes)>1).sum()),
                                'near_duplicate_cluster_rate':float((sub.cluster_id.map(sizes)>1).mean())})
    csv(duplicate_rates,'duplicate_rates.csv')
    excluded_counts=original.loc[original.generator.str.lower().isin(['glm','glm-5','grok']),'generator'].value_counts().to_dict()
    manifest={'seed':SEED,'input_sha256':sha(raw),'input_n':len(original),'excluded_generators':excluded_counts,
      'filtered_n':len(original)-sum(excluded_counts.values()),'deduplicated_n':len(df),'clusters':df.cluster_id.nunique(),
      'quadrants':df.quadrant.value_counts().to_dict(),'exact_removed':len(duplicate_rows),'conflict_quarantined':len(conflicts),
      'privacy_rows':{k:sum(r[k]>0 for r in privacy) for k in PRIVACY},
      'privacy_limit':'regex + agent review, not guaranteed exhaustive name/address recognition',
      'cross_source_near_pairs':sum(r['cross_source'] and r['linked'] for r in pairs),
      'thresholds':{'jaccard':0.7,'cosine':0.9,'selection':'prespecified; sensitivity checked; no user review'},
      'embedding_model':args.embedding_model,'embedding_revision':getattr(model.config,'_commit_hash',None),
      'data_sha256':sha(OUT/'clustered.csv'),'brand_sha256':sha(OUT/'brand_lexicon.txt'),
      'frozen':True,'review_policy':'user waived manual signoff; original uncertain labels retained and flagged'}
    save_json(OUT/'manifest.json',manifest); print(json.dumps(manifest,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
