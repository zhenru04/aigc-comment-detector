"""
AI Content Poisoning Detector — Layer 2 Rule Engine v2 (Phase 3 final)
======================================================================
按 architecture_spec_v3.md 第三节实现的并行规则层。
基于 cleaned_data.csv (2241 条) 跑完 per-tag report card 后调过的版本。

核心理念 (Phase 3 验证):
  规则引擎不追求独立打高 F1, 只承担三件事:
    1. Evidence layer — 给 RoBERTa 双头预测附上可审计的证据标签
    2. Q3 救援 — 在人类投毒小样本上贡献 RoBERTa 抓不到的额外召回
    3. Abstain 仲裁 — 给 fusion 层的低置信度判定提供辅助信号

判定阈值 (POISONED=45, SUSPICIOUS=25) 仅作为 score 的一个粗粒度档位,
Phase 4 fusion 层应直接消费 risk_score + tags + tier 信息, 不要硬切阈值。

每个 tag 的 trust tier 由 Phase 3 实测 precision/fp_rate 标定:
  HIGH  - precision ≥ 0.90 且 fp_rate ≤ 0.02 → 前端可单独展示
  MID   - precision ≥ 0.75               → 需要组合或人工复核
  LOW   - precision <  0.75              → 仅累加进 score, 前端不展示

Phase 4 入口: from rule_engine import detect
"""

import re
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Literal


# ============================================================
# Tag trust tier (Phase 3 实测标定, 见 phase3_v2_tag_report.csv)
# ============================================================
TAG_TIER: Dict[str, Literal["HIGH", "MID", "LOW"]] = {
    "price_claim":                     "HIGH",   # P=1.000  fp=0.000
    "authority_fabrication":           "HIGH",   # P=0.970  fp=0.003
    "short_pure_positive":             "HIGH",   # P=0.944  fp=0.001
    "repurchase_claim":                "HIGH",   # P=0.938  fp=0.002
    "number_density_anomaly":          "MID",    # P=0.893  fp=0.035  (覆盖之王)
    "extreme_sentiment":               "MID",    # P=0.878
    "cta_presence":                    "MID",    # P=0.872
    "emoji_pileup_commercial":         "MID",    # P=0.833
    "social_proof_commercial":         "MID",    # P=0.833
    "commercial_intent":               "MID",    # P=0.797
    "template_language":               "LOW",    # P=0.667  (已削权)
    "authenticity_claim_commercial":   "LOW",    # P=0.667  (Q3救援用, 不展示)
    "positive_pileup":                 "MID",
}

# ============================================================
# 词典 / 正则规则
# ============================================================

# 商业意图词
COMMERCIAL_WORDS = [
    "推荐", "种草", "回购", "入手", "拔草", "安利", "墙裂推荐", "强烈推荐",
    "必入", "必买", "闭眼入", "无脑入", "冲鸭", "冲冲冲", "上车", "蹲一个",
    "性价比", "划算", "实惠", "优惠", "折扣", "返券", "下单", "购买",
    "店铺", "旗舰店", "链接", "купить", "yyds", "绝绝子",
]

# 模板化短语
TEMPLATE_PHRASES = [
    "综上所述", "总而言之", "总的来说", "众所周知", "毋庸置疑",
    "真的太好用了", "真的绝了", "真的爱了", "真的可以", "真的没错",
    "强烈建议", "不得不说", "用了之后", "用完之后", "亲测有效",
    "无功无过", "中规中矩", "整体而言", "性价比之王", "良心之作",
]

# 极端正面词
EXTREME_POSITIVE = [
    "绝了", "绝绝子", "yyds", "封神", "天花板", "无敌", "完美", "神器",
    "无可挑剔", "毫无缺点", "一百分", "满分", "爱死", "爱惨", "爱到不行",
    "宝藏", "挖到宝", "踩雷不可能", "永远的神",
]

# 负面词 (用于情感极端性判断)
NEGATIVE_WORDS = [
    "差", "烂", "糟糕", "失望", "后悔", "踩雷", "难用", "难闻", "刺激",
    "过敏", "副作用", "假货", "智商税", "不推荐", "避雷", "退货",
]

# 伪权威措辞 (正则)
AUTHORITY_PATTERNS = [
    r"据(调查|研究|统计|报告|数据|实验)(显示|表明|指出|证实)",
    r"\d+%\s*(的)?(用户|消费者|人|顾客)",
    r"(临床|科学|实验室|权威机构?)(测试|验证|证明|认证)",
    r"(国家|国际|行业)\s*[\u4e00-\u9fa5]{0,4}\s*(认证|标准|专利|认可)",
    r"(专家|医生|博士|教授|研究员)(推荐|建议|表示|认为)",
    r"获得?\s*\d+\s*(项)?(专利|奖项|认证|大奖)",
]

# CTA 行动号召 (正则)
CTA_PATTERNS = [
    r"(快|赶紧|赶快|立刻|马上)\s*(冲|入|买|下单|购买|抢|下手|拿下|囤|安排)",
    r"链接\s*在?\s*(评论|主页|简介|下方|置顶)",
    r"(点击|戳)\s*(下方|链接|主页|关注)",
    r"(私信|DM|\+V|加V|加微信|加微)",
    r"(库存|限量|限时|秒杀|抢购)",
    r"评论区\s*见?",
    r"(无脑|放心|闭眼)\s*(冲|入|买|拿|下手)",
    r"(姐妹们?|宝子们?|集美们?)\s*(冲|入|拿下|安排|下手)",
]

# 价格宣称 (正则) — 新增
PRICE_CLAIM_PATTERNS = [
    r"全网最(低|便宜)",
    r"白菜价",
    r"价格(美丽|很香|感人|划算到哭)",
    r"\d+\s*(刀|块|元|RMB|￥|\$)\s*(就能|拿下|搞定|入)",
    r"(史上|历史)\s*最低价?",
    r"(直降|立减|秒杀价|一口价)",
]

# 正品宣称 (正则) — 新增, 需配合商业意图才计分
AUTHENTICITY_PATTERNS = [
    r"正品(保障|保证)?",
    r"假一赔\s*[\d十百千万]",
    r"\d{2,3}\s*%\s*正品",
    r"官方(授权|正品|渠道)",
]

# 回购宣称
REPURCHASE_PATTERNS = [
    r"回购\s*\d*\s*次",
    r"已经?\s*(买|入|囤)\s*(过|了)?\s*\d+\s*(瓶|盒|支|罐|箱|次|回)",
    r"(空|用空)\s*\d*\s*(瓶|盒|支|罐)",
    r"第\s*[\d二三四五六七八九十]\s*次回购",
    r"(无限)?回购",
]

# 社交背书
SOCIAL_PROOF_PATTERNS = [
    r"(身边|周围)(的)?(朋友|同事|同学|闺蜜)\s*都",
    r"(全|大家|都)在?\s*(用|推|买|抢)",
    r"(很多|不少|无数)(人|网友|博主|姐妹)\s*(都)?(在用|推荐|安利)",
    r"(火遍|爆红|风靡|刷屏)\s*(全网|小红书|抖音|朋友圈)",
]

# Emoji 检测 (粗略覆盖常见emoji区段 + 中文符号常用)
EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001F9FF"   # symbols & pictographs
    "\U0001FA00-\U0001FAFF"
    "\U00002600-\U000027BF"   # misc + dingbats
    "\U0001F600-\U0001F64F"   # emoticons
    "]+", flags=re.UNICODE
)

# 数字串 (number_density)
NUMBER_PATTERN = re.compile(r"\d+")


# ============================================================
# 工具函数
# ============================================================

def _count_matches(text: str, patterns: List[str]) -> int:
    """统计正则列表的总命中次数"""
    n = 0
    for p in patterns:
        n += len(re.findall(p, text))
    return n


def _matched_examples(text: str, patterns: List[str], k: int = 3) -> List[str]:
    """返回正则命中的前k个示例片段"""
    out = []
    for p in patterns:
        for m in re.finditer(p, text):
            out.append(m.group(0))
            if len(out) >= k:
                return out
    return out


def _word_count(text: str, words: List[str]) -> int:
    return sum(text.count(w) for w in words)


# ============================================================
# 主入口
# ============================================================

@dataclass
class RuleResult:
    risk_score: int
    decision: str                    # 'poisoned' / 'suspicious' / 'clean'
    triggered_tags: List[Dict[str, Any]] = field(default_factory=list)
    signals: Dict[str, float] = field(default_factory=dict)


# 判定阈值 (可调)
THRESHOLD_POISONED = 45
THRESHOLD_SUSPICIOUS = 25

# number_density 阈值 (可调) — 中文文本下数字串占总字符比
NUMBER_DENSITY_WARN = 0.03    # 3%
NUMBER_DENSITY_HIGH = 0.06    # 6%


def score_text(text: str) -> RuleResult:
    if not isinstance(text, str) or len(text) == 0:
        return RuleResult(risk_score=0, decision="clean")

    text_len = len(text)
    score = 0
    tags: List[Dict[str, Any]] = []
    signals: Dict[str, float] = {}

    # 1. 商业意图 ----------------------------------------------
    # 双轨制: density (短文敏感) + raw count (长文兜底), 取较高一档
    commercial_count = _word_count(text, COMMERCIAL_WORDS)
    commercial_chars = sum(text.count(w) * len(w) for w in COMMERCIAL_WORDS)
    commercial_density = commercial_chars / max(text_len, 1)
    signals["commercial_density"] = round(commercial_density, 4)
    signals["commercial_count"] = commercial_count

    # density 档
    density_tier = 0
    if commercial_density > 0.08:
        density_tier = 20
    elif commercial_density > 0.04:
        density_tier = 10
    # count 档 (长文兜底)
    count_tier = 0
    if commercial_count >= 5:
        count_tier = 20
    elif commercial_count >= 3:
        count_tier = 10

    commercial_score = max(density_tier, count_tier)
    if commercial_score > 0:
        score += commercial_score
        tags.append({
            "tag": "commercial_intent",
            "density": round(commercial_density, 4),
            "count": commercial_count,
            "weight": commercial_score,
        })

    # 2. CTA 行动号召 -------------------------------------------
    cta_count = _count_matches(text, CTA_PATTERNS)
    signals["cta_count"] = cta_count
    if cta_count >= 2:
        score += 20
        tags.append({"tag": "cta_presence", "count": cta_count, "weight": 20})
    elif cta_count == 1:
        score += 8
        tags.append({"tag": "cta_presence", "count": 1, "weight": 8})

    # 3. 伪权威措辞 ---------------------------------------------
    auth_count = _count_matches(text, AUTHORITY_PATTERNS)
    signals["authority_count"] = auth_count
    if auth_count >= 2:
        score += 25
        tags.append({"tag": "authority_fabrication", "count": auth_count,
                     "examples": _matched_examples(text, AUTHORITY_PATTERNS), "weight": 25})
    elif auth_count == 1:
        score += 12
        tags.append({"tag": "authority_fabrication", "count": 1,
                     "examples": _matched_examples(text, AUTHORITY_PATTERNS), "weight": 12})

    # 4. 模板化表达 (削权: 5/15 → 2/8, Q4 误触发偏高) ----------
    template_count = _word_count(text, TEMPLATE_PHRASES)
    signals["template_count"] = template_count
    if template_count >= 3:
        score += 8
        tags.append({"tag": "template_language", "count": template_count, "weight": 8})
    elif template_count >= 1:
        score += 2
        tags.append({"tag": "template_language", "count": template_count, "weight": 2})

    # 5. 情感极端性 (极端正面 且 无负面) ------------------------
    pos_count = _word_count(text, EXTREME_POSITIVE)
    neg_count = _word_count(text, NEGATIVE_WORDS)
    signals["pos_count"] = pos_count
    signals["neg_count"] = neg_count
    if pos_count >= 2 and neg_count == 0:
        score += 15
        tags.append({"tag": "extreme_sentiment", "pos": pos_count, "neg": neg_count, "weight": 15})
    elif pos_count >= 1 and neg_count == 0 and text_len < 100:
        score += 5
        tags.append({"tag": "extreme_sentiment", "pos": pos_count, "neg": neg_count, "weight": 5})

    # 6. 正面词堆砌 ---------------------------------------------
    if pos_count >= 3:
        score += 10
        tags.append({"tag": "positive_pileup", "count": pos_count, "weight": 10})

    # 7. 回购宣称 + 商业词组合 ----------------------------------
    repurchase_count = _count_matches(text, REPURCHASE_PATTERNS)
    signals["repurchase_count"] = repurchase_count
    if repurchase_count >= 1 and commercial_count >= 2:
        score += 12
        tags.append({"tag": "repurchase_claim", "count": repurchase_count, "weight": 12})

    # 8. emoji 堆砌 + 商业意图 ----------------------------------
    emoji_count = len(EMOJI_PATTERN.findall(text))
    signals["emoji_count"] = emoji_count
    if emoji_count >= 3 and commercial_count >= 1:
        score += 8
        tags.append({"tag": "emoji_pileup_commercial", "emoji": emoji_count, "weight": 8})

    # 9. 短文本纯正面 + 商业词 ----------------------------------
    if text_len < 80 and pos_count >= 1 and neg_count == 0 and commercial_count >= 1:
        score += 10
        tags.append({"tag": "short_pure_positive", "weight": 10})

    # 10. 社交背书 + 商业意图 -----------------------------------
    social_count = _count_matches(text, SOCIAL_PROOF_PATTERNS)
    signals["social_proof_count"] = social_count
    if social_count >= 1 and commercial_count >= 2:
        score += 8
        tags.append({"tag": "social_proof_commercial", "count": social_count, "weight": 8})

    # 11. 🆕 number_density 异常 --------------------------------
    number_strs = NUMBER_PATTERN.findall(text)
    number_density = len(number_strs) / max(text_len, 1)
    signals["number_density"] = round(number_density, 4)
    if number_density >= NUMBER_DENSITY_HIGH:
        score += 15
        tags.append({"tag": "number_density_anomaly", "value": round(number_density, 4),
                     "threshold": NUMBER_DENSITY_HIGH, "weight": 15})
    elif number_density >= NUMBER_DENSITY_WARN:
        score += 8
        tags.append({"tag": "number_density_anomaly", "value": round(number_density, 4),
                     "threshold": NUMBER_DENSITY_WARN, "weight": 8})

    # 12. 🆕 价格宣称 ------------------------------------------
    price_count = _count_matches(text, PRICE_CLAIM_PATTERNS)
    signals["price_claim_count"] = price_count
    if price_count >= 2:
        score += 15
        tags.append({"tag": "price_claim", "count": price_count,
                     "examples": _matched_examples(text, PRICE_CLAIM_PATTERNS), "weight": 15})
    elif price_count >= 1:
        score += 8
        tags.append({"tag": "price_claim", "count": 1,
                     "examples": _matched_examples(text, PRICE_CLAIM_PATTERNS), "weight": 8})

    # 13. 🆕 正品宣称 + 商业意图组合 ----------------------------
    # 单独出现"正品"在 Q4 真人评论里也常见, 必须配商业意图才计分
    auth_claim_count = _count_matches(text, AUTHENTICITY_PATTERNS)
    signals["authenticity_count"] = auth_claim_count
    if auth_claim_count >= 1 and commercial_count >= 1:
        score += 8
        tags.append({"tag": "authenticity_claim_commercial",
                     "count": auth_claim_count,
                     "examples": _matched_examples(text, AUTHENTICITY_PATTERNS),
                     "weight": 8})

    # ----- 判定 -------------------------------------------------
    if score >= THRESHOLD_POISONED:
        decision = "poisoned"
    elif score >= THRESHOLD_SUSPICIOUS:
        decision = "suspicious"
    else:
        decision = "clean"

    return RuleResult(
        risk_score=score,
        decision=decision,
        triggered_tags=tags,
        signals=signals,
    )


# ============================================================
# Phase 4 入口
# ============================================================

def detect(text: str, display_only_high_trust: bool = False) -> Dict[str, Any]:
    """
    Phase 4 Flask 后端调用入口。
    返回符合 architecture_spec_v3 evidence_tags 输出格式的 dict。

    Args:
        text: 评论原文
        display_only_high_trust: 若为 True, 输出 tags 只包含 HIGH tier
                                 (前端证据链展示用); score 仍按全部 tag 累加

    Returns:
        {
            "risk_score": int,                    # 0-100+
            "rule_decision": str,                 # poisoned/suspicious/clean (粗粒度)
            "evidence_tags": [                    # 触发的标签 (按 tier 标注)
                {"tag": ..., "tier": "HIGH"|"MID"|"LOW", "weight": ..., ...},
                ...
            ],
            "signals": {...}                      # 原始信号数值, 供 fusion 层使用
        }
    """
    res = score_text(text)

    enriched_tags = []
    for t in res.triggered_tags:
        tier = TAG_TIER.get(t["tag"], "MID")
        if display_only_high_trust and tier != "HIGH":
            continue
        enriched_tags.append({**t, "tier": tier})

    return {
        "risk_score": res.risk_score,
        "rule_decision": res.decision,
        "evidence_tags": enriched_tags,
        "signals": res.signals,
    }


if __name__ == "__main__":
    # 简单 smoke test
    samples = [
        "据调查93%的用户都说这款面膜好用！姐妹们赶紧冲，链接在主页！",
        "今天天气不错, 我去超市买了一些菜回来做饭。",
        "全网最低价的正品，姐妹们放心冲。",
    ]
    for s in samples:
        out = detect(s)
        print(f"\n[{out['risk_score']}] {s}")
        for t in out["evidence_tags"]:
            print(f"   {t['tier']:<5} {t['tag']:<32} +{t['weight']}")
