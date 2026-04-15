"""
方法 4：拼接 + 分块矩阵融合模型
output = emotion_fc(feat_e) + gender_fc(feat_g)
等价于 [A,B] @ [C;D] = AC + BD
可训练参数：emotion_fc + gender_fc
"""

import torch
import torch.nn as nn


class ConcatBlockFusion(nn.Module):
    def __init__(self, emotion_model, gender_model, num_classes=4, feature_dim=180):
        super(ConcatBlockFusion, self).__init__()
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

        # 性别分支分类头（0初始化，可训练）
        self.gender_fc = nn.Linear(feature_dim, num_classes)
        nn.init.zeros_(self.gender_fc.weight)
        nn.init.zeros_(self.gender_fc.bias)

    def forward(self, emotion_data, gender_data):
        # 情绪模型保持冻结
        self.emotion_model.eval()
        with torch.no_grad():
            feat_e = self.emotion_model.extract_features(emotion_data)  # (B, 180)
        
        # 性别模型切换到 eval 模式但不包裹 no_grad，使 unified_proj 可以训练
        self.gender_model.eval()
        feat_g = self.gender_model.extract_features(gender_data)    # (B, 180)

        out_e = self.emotion_fc(feat_e)  # (B, 4) = AC
        out_g = self.gender_fc(feat_g)   # (B, 4) = BD
        return out_e + out_g             # AC + BD
