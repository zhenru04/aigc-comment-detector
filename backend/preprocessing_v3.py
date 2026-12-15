"""Explicit spellings only for ambiguous brands; one frozen policy for train/inference."""
import json,re,unicodedata
from pathlib import Path
from functools import lru_cache
PRODUCT=r'(?:修护精华|精华水|精华液|面膜|面霜|精华|乳液|防晒|洁面|洗面奶|爽肤水|发光水|修护霜|护肤品|眼霜|水乳|品牌|电脑|笔记本)'

def term_pattern(word,mode):
    w=re.escape(word)
    if mode=='single_explicit':
        return rf'(?<=[“「『\"\']){w}(?=[”」』\"\'])|(?i:Whoo\s*{w}|The history of Whoo)'
    if mode=='context_explicit':
        return rf'(?<=[“「『\"\']){w}(?=[”」』\"\'])|{w}(?=(?:的)?{PRODUCT})'
    if word.isascii():return rf'(?<![A-Za-z0-9]){w}(?![A-Za-z0-9])'
    return w

@lru_cache(maxsize=8)
def pattern(path):
    spec=json.loads(Path(path).read_text(encoding='utf-8'))
    entries=sorted(spec['entries'],key=lambda x:(-len(x['term']),x['term']))
    return re.compile('|'.join('(?:'+term_pattern(x['term'],x['mode'])+')' for x in entries),re.I)

def mask_brands(text,policy):
    return pattern(str(policy)).sub('[品牌]',unicodedata.normalize('NFKC',str(text)))
