"""Shared, versioned brand masking; preserves punctuation and writing style."""
from functools import lru_cache
from pathlib import Path
import re
import unicodedata

LEXICON = Path(__file__).resolve().parents[1] / 'data' / 'governance_v2' / 'brand_lexicon.txt'

@lru_cache(maxsize=8)
def brand_pattern(path: str):
    words = [x.strip() for x in Path(path).read_text(encoding='utf-8-sig').splitlines()
             if x.strip() and not x.startswith('#')]
    parts = []
    for word in sorted(set(words), key=lambda x: (-len(x), x)):
        part = re.escape(word)
        if word.isascii():
            part = r'(?<![A-Za-z])' + part + r'(?![A-Za-z])'
        parts.append(part)
    return re.compile('|'.join(parts), re.I) if parts else None

def mask_brands(text: str, lexicon=LEXICON) -> str:
    text = unicodedata.normalize('NFKC', str(text))
    pattern = brand_pattern(str(lexicon))
    return pattern.sub('[品牌]', text) if pattern else text
