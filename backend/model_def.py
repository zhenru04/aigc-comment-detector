"""
model_def.py
------------
DualHeadRobertaClassifier —— 与 Colab 训练 notebook (Cell 8) 完全一致的模型定义。
model_bundle.pt 里的 state_dict 按这个结构保存，改动本文件会导致加载失败。

训练时用 pretrained=True（需要基座权重）；
推理时后端传 pretrained=False（权重全部来自 checkpoint，不必下载基座）。
"""

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


class DualHeadRobertaClassifier(nn.Module):
    """
    双头 RoBERTa 分类器：
      - encoder: chinese-roberta-wwm-ext（最后 2 层解冻，其余冻结）
      - source_head: 二分类 (human / ai)
      - intent_head: 二分类 (clean / poisoned)

    forward 返回 tuple: (source_logits, intent_logits)
    """

    def __init__(self, model_name: str, dropout: float = 0.3, pretrained: bool = True):
        """
        pretrained=False 时只按 config 搭空壳，不下载 400MB 预训练权重。
        推理场景（后端加载 model_bundle.pt）应该用 False：
        权重马上会被 load_state_dict 全量覆盖，下载纯属浪费，
        而且会让"没网/HF 被墙"变成启动失败的原因。
        """
        super().__init__()
        if pretrained:
            self.encoder = AutoModel.from_pretrained(model_name)
        else:
            self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(model_name))
        hidden_size = self.encoder.config.hidden_size

        self.dropout = nn.Dropout(dropout)
        self.source_head = nn.Linear(hidden_size, 2)
        self.intent_head = nn.Linear(hidden_size, 2)

        self.freeze_layers()

    def freeze_layers(self):
        # 1) 先默认全部冻结
        for param in self.encoder.parameters():
            param.requires_grad = False

        # 2) 解冻最后 2 层 encoder
        encoder_layers = self.encoder.encoder.layer
        for layer in encoder_layers[-2:]:
            for param in layer.parameters():
                param.requires_grad = True

        # 3) embeddings 保持冻结
        for param in self.encoder.embeddings.parameters():
            param.requires_grad = False

        # 4) 分类头始终可训练
        for param in self.source_head.parameters():
            param.requires_grad = True
        for param in self.intent_head.parameters():
            param.requires_grad = True

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                token_type_ids: torch.Tensor = None):
        if token_type_ids is not None:
            outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )
        else:
            outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            )

        # 使用 [CLS] 位置特征
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)

        source_logits = self.source_head(cls_output)
        intent_logits = self.intent_head(cls_output)
        return source_logits, intent_logits
