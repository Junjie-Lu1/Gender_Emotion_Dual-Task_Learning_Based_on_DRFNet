"""
方法 3：类残差连接融合模型
new_logits = emotion_logits + sigmoid(a) * gender_logits
可训练参数：emotion_fc + gender_fc + residual_weight
退化条件：当 a→-inf (sigmoid→0) 时等同于原始情绪模型
"""

import torch
import torch.nn as nn


class ResidualFusion(nn.Module):
    def __init__(self, emotion_model, gender_model, num_classes=4, feature_dim=180):
        super(ResidualFusion, self).__init__()
        self.emotion_model = emotion_model
        self.gender_model = gender_model

        # 解冻性别模型的 unified_proj 层，使其可训练
        for param in self.gender_model.unified_proj.parameters():
            param.requires_grad = True

        # 情绪分支分类头（从预训练权重初始化，可训练）
        self.emotion_fc = nn.Linear(feature_dim, num_classes)
        with torch.no_grad():
            self.emotion_fc.weight.copy_(emotion_model.fc.weight)
            self.emotion_fc.bias.copy_(emotion_model.fc.bias)

        # 性别分支新分类头（随机初始化，可训练）
        self.gender_fc = nn.Linear(feature_dim, num_classes)

        # 残差权重，直接作为系数 a，初始化为 0（不使用 sigmoid，梯度更稳定）
        self.residual_weight = nn.Parameter(torch.tensor(0.0))

    def forward(self, emotion_data, gender_data):
        # 情绪模型保持冻结
        self.emotion_model.eval()
        with torch.no_grad():
            feat_e = self.emotion_model.extract_features(emotion_data)  # (B, 180)
        
        # 性别模型切换到 eval 模式但不包裹 no_grad，使 unified_proj 可以训练
        self.gender_model.eval()
        feat_g = self.gender_model.extract_features(gender_data)    # (B, 180)

        emotion_logits = self.emotion_fc(feat_e)    # (B, 4)
        gender_logits = self.gender_fc(feat_g)      # (B, 4)
        # 直接使用 residual_weight 作为系数 a（不经过 sigmoid，梯度更稳定）
        a = self.residual_weight.clamp(0.0, 1.0)  # 限制在 [0, 1] 范围
        final_logits = emotion_logits + a * gender_logits  # (B, 4)
        return final_logits

    def get_residual_weight(self):
        """返回当前残差权重"""
        return self.residual_weight.item()
