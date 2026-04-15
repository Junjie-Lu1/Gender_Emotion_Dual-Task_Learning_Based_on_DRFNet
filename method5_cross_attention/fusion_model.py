"""
方法 5：交叉注意力融合模型
将两个 180 维特征堆叠为 (B,2,180)，经 Transformer 层后 flatten 为 (B,360)，再分类。
可训练参数：TransformerEncoderLayer + classifier
"""

import torch
import torch.nn as nn


class CrossAttentionFusion(nn.Module):
    def __init__(self, emotion_model, gender_model, num_classes=4, feature_dim=180,
                 nhead=5, dim_feedforward=256, dropout=0.3):
        super(CrossAttentionFusion, self).__init__()
        self.emotion_model = emotion_model
        self.gender_model = gender_model

        # 解冻性别模型的 unified_proj 层，使其可训练
        for param in self.gender_model.unified_proj.parameters():
            param.requires_grad = True

        # Transformer 层：两个 token 之间的交叉注意力
        self.transformer_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )

        # 分类头：flatten (B,2,180) → (B,360) → (B,4)
        self.classifier = nn.Linear(feature_dim * 2, num_classes)

    def forward(self, emotion_data, gender_data):
        # 情绪模型保持冻结
        self.emotion_model.eval()
        with torch.no_grad():
            feat_e = self.emotion_model.extract_features(emotion_data)  # (B, 180)
        
        # 性别模型切换到 eval 模式但不包裹 no_grad，使 unified_proj 可以训练
        self.gender_model.eval()
        feat_g = self.gender_model.extract_features(gender_data)    # (B, 180)

        stacked = torch.stack([feat_e, feat_g], dim=1)     # (B, 2, 180)
        attended = self.transformer_layer(stacked)          # (B, 2, 180)
        flat = attended.reshape(attended.size(0), -1)       # (B, 360)
        logits = self.classifier(flat)                      # (B, 4)
        return logits
