# AIGC 评论检测器｜来源识别与操纵风险分流

公开发行版 **v2.0.0** 对应研究版本 **MVP v4**。仓库提供源码、评估汇总和免权重测试。真实推理需另备本地模型。

中文评论审核预筛原型，面向内容审核和风控团队。共享的中文 RoBERTa 编码器同时输出来源与疑似操纵风险。意图分数决定自动通过、自动标记或转人工，来源未定不会单独触发复核。系统不执行删除或封号。

[项目说明与架构](docs/project_overview_mvp_v4.md) · [数据与使用边界](DISCLAIMER.md) · [默认策略依据](experiments/mvp_v4/protocol_acceptance.json)

## MVP v4 的开发评估

在 1,711 条样本上按近重复簇做外层五折评估。默认使用 v3 双头权重与 v4 分流策略，规则升级与 TF-IDF 初筛默认关闭。两个 0.5% 均为内层选门槛目标，默认组合在开发评估后选定。

| 同一预算下的折外结果 | 全量双头 | 启用 TF-IDF 初筛 |
|---|---:|---:|
| 风险漏放 | 3/719 | 4/719 |
| 正常误标 | 4/992 | 4/992 |
| 真人正常误标 | 4/139 | 4/139 |
| 真人正常复核 | 30/139 | 20/139 |
| 需人工复核 | 132/1,711 | 86/1,711 |
| 计算过来源的评论 | 1,711 | 847 |

初筛少审 46 条，额外漏放 1 条真人风险评论。快速通过的评论没有来源判断。真人风险样本仅 14 条，默认策略自动标记其中 5 条，另有 9 条交人工。单种子对照未证明来源头能提升意图识别，保留双头是为了同时提供两个信号。

查看 [144 组结果](experiments/mvp_v4/standard_results.csv)、[风险占比情景](experiments/mvp_v4/scenario_projections.csv)和[来源占比情景](experiments/mvp_v4/source_prevalence_projections.csv)。数据多次用于开发，指标不代表线上表现。

## 运行与验证

公开版提供源码、页面、协议和汇总结果。训练语料、逐条预测及模型权重不随仓库发布。使用 Python 3.11 安装依赖后，可直接运行无需权重的测试。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s experiments/mvp_v4 -p "test_*.py"
node experiments/mvp_v4/test_frontend.cjs
```

实际推理还需要本地的 `models/v3/` 模型包、分词器与品牌策略，以及 `experiments/cascade_v1/tfidf_screener.joblib`。两种模式启动推理时都要加载这些文件。备齐后运行 `python experiments/mvp_v4/service.py`，访问 http://127.0.0.1:5001 。批量调用使用 `POST /api/batch`。完整重训和逐条核验依赖未公开的研究数据与中间产物。

## 代码导航

- [数据治理](scripts/v3/govern.py)与[分组训练](scripts/v3/experiment.py)
- [模型结构](backend_v3/model_def.py)与[初筛训练](experiments/cascade_v1/run.py)
- [双头和单头对照](experiments/mvp_v4/train_compare.py)、[分流策略](experiments/mvp_v4/common.py)与[推理服务](experiments/mvp_v4/runtime.py)
- [数据汇总](data/governance_v3/manifest.json)与[训练隔离检查](results/v3/verification.json)
