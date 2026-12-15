"""Pickle-safe module-level wrapper; segmentation behavior remains jieba.lcut."""
import jieba
def tokenize(text):
    return jieba.lcut(text)
