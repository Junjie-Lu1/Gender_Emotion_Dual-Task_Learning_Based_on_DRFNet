"""
方法 1：门控融合模型
特征 C = a * feat_emotion + (1-a) * feat_gender
可训练参数：gate (标量) + classifier (Linear(180, 4))
退化条件：当 a=1 时等同于原始情绪模型
"""

import torch
import torch.nn as nn


class GatingFusion(nn.Module):
    def __init__(self, emotion_model, gender_model, num_classes=4, feature_dim=180):
        """
        Args:
            emotion_model: 已加载权重并冻结的情绪模型 (Model2)
            gender_model: 已加载权重并冻结的性别模型 (GenderCascadeFreqChannel)
            num_classes: 情绪类别数
            feature_dim: 特征维度
        """
        super(GatingFusion, self).__init__()
        self.emotion_model = emotion_model
        self.gender_model = gender_model

        # 解冻性别模型的 unified_proj 层，使其可训练
        for param in self.gender_model.unified_proj.parameters():
            param.requires_grad = True

        # 门控参数，直接作为融合权重 a，初始化为 1.0（接近情绪模型）
        self.gate = nn.Parameter(torch.tensor(1.0))

        # 分类头，从情绪模型的 fc 层复制权重作为初始化
        self.classifier = nn.Linear(feature_dim, num_classes)
        with torch.no_grad():
            self.classifier.weight.copy_(emotion_model.fc.weight)
            self.classifier.bias.copy_(emotion_model.fc.bias)

    def forward(self, emotion_data, gender_data):
        """
        Args:
            emotion_data: dict with 14 keys (region1-7, tran_fea1-7)
            gender_data: tensor (B, 62, 5)
        Returns:
            logits: (B, num_classes)
        """
        # 情绪模型保持冻结
        self.emotion_model.eval()
        with torch.no_grad():
            feat_e = self.emotion_model.extract_features(emotion_data)   # (B, 180)
        
        # 性别模型切换到 eval 模式但不包裹 no_grad，使 unified_proj 可以训练
        self.gender_model.eval()
        feat_g = self.gender_model.extract_features(gender_data)     # (B, 180)

        # 直接使用 gate 作为权重 a（不经过 sigmoid，梯度更稳定）
        a = self.gate.clamp(0.0, 1.0)  # 限制在 [0, 1] 范围
        fused = a * feat_e + (1 - a) * feat_g  # (B, 180)
        logits = self.classifier(fused)          # (B, 4)
        return logits

    def get_gate_value(self):
        """返回当前门控值"""
        return self.gate.item()
