"""Unchanged 19 features extracted from the historical baseline."""
import re, math, jieba
import numpy as np
FIRST_PERSON = set("我 我们 我的 咱 咱们 俺".split())

EMOJI_PATTERN = re.compile(r'[\U0001f600-\U0001f64f\U0001f300-\U0001f5ff\U0001f680-\U0001f6ff\U0001f900-\U0001f9ff]+')

NUMBER_PATTERN = re.compile(r'\d+\.?\d*%?')

def extract_features(text):
    """提取单条文本的19维文体特征"""
    text = str(text)
    words = list(jieba.cut(text))
    words_clean = [w.strip() for w in words if w.strip() and not re.match(r'^\W+$', w)]
    sentences = re.split(r'[。！？!?\n]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    from collections import Counter
    
    n_chars = len(text)
    n_words = len(words_clean)
    n_sentences = max(len(sentences), 1)
    
    # 词汇多样性
    unique_words = set(words_clean)
    n_unique = len(unique_words)
    ttr = n_unique / max(n_words, 1)
    
    # 低频词
    word_freq = Counter(words_clean)
    hapax = sum(1 for w, c in word_freq.items() if c == 1)
    hapax_rate = hapax / max(n_unique, 1)
    
    # 词汇熵
    if n_words > 0:
        probs = [c / n_words for c in word_freq.values()]
        vocab_entropy = -sum(p * math.log2(p) for p in probs if p > 0)
    else:
        vocab_entropy = 0
    
    # 句法
    sent_lengths = [len(s) for s in sentences]
    avg_sent_len = np.mean(sent_lengths) if sent_lengths else 0
    std_sent_len = np.std(sent_lengths) if len(sent_lengths) > 1 else 0
    max_min_ratio = max(sent_lengths) / max(min(sent_lengths), 1) if sent_lengths else 1
    
    # 标点
    n_exclamation = len(re.findall(r'[！!]+', text))
    n_question = len(re.findall(r'[？?]+', text))
    n_ellipsis = len(re.findall(r'[…。]{2,}|\.{2,}', text))
    n_emoji = len(EMOJI_PATTERN.findall(text))
    n_parentheses = len(re.findall(r'[（()）]', text))
    
    punct_density = (n_exclamation + n_question + n_ellipsis) / max(n_chars, 1) * 100
    excl_density = n_exclamation / max(n_sentences, 1)
    
    # 第一人称
    first_person_count = sum(1 for w in words_clean if w in FIRST_PERSON)
    first_person_rate = first_person_count / max(n_words, 1)
    
    # 数字
    n_numbers = len(NUMBER_PATTERN.findall(text))
    number_density = n_numbers / max(n_sentences, 1)
    
    # 其他
    avg_word_len = np.mean([len(w) for w in words_clean]) if words_clean else 0
    paragraphs = [p.strip() for p in text.split('\n') if p.strip()]
    n_paragraphs = len(paragraphs)
    
    return [n_chars, n_words, n_sentences, ttr, hapax_rate, vocab_entropy,
            avg_sent_len, std_sent_len, max_min_ratio, punct_density,
            excl_density, n_question, n_ellipsis, n_emoji, n_parentheses,
            first_person_rate, number_density, avg_word_len, n_paragraphs]

FEATURE_NAMES = [
    "n_chars", "n_words", "n_sentences", "ttr", "hapax_rate", "vocab_entropy",
    "avg_sent_len", "std_sent_len", "max_min_sent_ratio", "punct_density",
    "excl_density", "n_question", "n_ellipsis", "n_emoji", "n_parentheses",
    "first_person_rate", "number_density", "avg_word_len", "n_paragraphs"
]
