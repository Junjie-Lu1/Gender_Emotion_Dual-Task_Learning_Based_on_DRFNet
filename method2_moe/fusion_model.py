"""
方法 2：MoE 融合模型
门控权重由 MLP 根据输入动态生成：weights = softmax(MLP(cat(feat_e, feat_g)))
可训练参数：gate_mlp + classifier (Linear(180, 4))
"""

import torch
import torch.nn as nn


class MoEFusion(nn.Module):
    def __init__(self, emotion_model, gender_model, num_classes=4, feature_dim=180,
                 hidden_dim=64):
        """
        Args:
            emotion_model: 已冻结的情绪模型
            gender_model: 已冻结的性别模型
            hidden_dim: MLP 隐藏层维度
        """
        super(MoEFusion, self).__init__()
        self.emotion_model = emotion_model
        self.gender_model = gender_model

        # 解冻性别模型的 unified_proj 层，使其可训练
        for param in self.gender_model.unified_proj.parameters():
            param.requires_grad = True

        # 门控 MLP：输入拼接特征 (360) → 输出 2 个权重
        self.gate_mlp = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2),
        )
        # 将输出层偏置设为 [1, 0]，使初始 logits 为 [1, 0]
        # softmax 后情绪分支权重接近 e/(e+1)≈0.73
        nn.init.zeros_(self.gate_mlp[2].weight)
        nn.init.constant_(self.gate_mlp[2].bias, 0.0)
        with torch.no_grad():
            self.gate_mlp[2].bias[0] = 1.0  # 情绪分支
            self.gate_mlp[2].bias[1] = 0.0  # 性别分支

        # 分类头，从情绪模型 fc 层初始化
        self.classifier = nn.Linear(feature_dim, num_classes)
        with torch.no_grad():
            self.classifier.weight.copy_(emotion_model.fc.weight)
            self.classifier.bias.copy_(emotion_model.fc.bias)

    def forward(self, emotion_data, gender_data):
        # 情绪模型保持冻结
        self.emotion_model.eval()
        with torch.no_grad():
            feat_e = self.emotion_model.extract_features(emotion_data)  # (B, 180)
        
        # 性别模型切换到 eval 模式但不包裹 no_grad，使 unified_proj 可以训练
        self.gender_model.eval()
        feat_g = self.gender_model.extract_features(gender_data)    # (B, 180)

        combined = torch.cat([feat_e, feat_g], dim=1)              # (B, 360)
        weights = torch.softmax(self.gate_mlp(combined), dim=1)    # (B, 2)
        w_e = weights[:, 0:1]  # (B, 1)
        w_g = weights[:, 1:2]  # (B, 1)

        fused = w_e * feat_e + w_g * feat_g  # (B, 180)
        logits = self.classifier(fused)       # (B, 4)
        return logits

    def get_gate_stats(self):
        """返回空字典（门控权重依赖输入，无法静态获取）"""
        return {}
