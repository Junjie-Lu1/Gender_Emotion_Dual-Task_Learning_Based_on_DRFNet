"""
合并的模型定义文件，包含：
- 情绪分类模型 Model2（来自 model.py / CNN.py / Transformer.py）
- 性别识别模型 GenderCascadeFreqChannel（来自 transformer_feq_channel.py）
两个模型均添加了 extract_features() 方法用于提取分类头前的 180 维特征。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from positional_encodings.torch_encodings import PositionalEncoding1D


# ======================== Transformer 组件 ========================

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None,
                 attn_drop_ratio=0., proj_drop_ratio=0.):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop_ratio)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop_ratio)
        self.layer_norm = nn.LayerNorm(dim)

    def forward(self, x):
        B, N, C = x.shape
        residual = x
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return self.layer_norm(x + residual)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.layer_norm = nn.LayerNorm(out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        residual = x
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return self.layer_norm(x + residual)


class Transformer_block(nn.Module):
    def __init__(self, dim=5, num_heads=5):
        super(Transformer_block, self).__init__()
        self.trans1 = nn.Sequential(
            Attention(dim=dim, num_heads=num_heads, qkv_bias=False,
                      attn_drop_ratio=0., proj_drop_ratio=0.),
            Mlp(in_features=dim, hidden_features=dim * 2, drop=0.),
        )

    def forward(self, x):
        x = self.trans1(x) + x
        return x


class Transformer_encoder(nn.Module):
    def __init__(self, dim=5, num_heads=5, tran_num=3):
        super(Transformer_encoder, self).__init__()
        self.trans = nn.ModuleList(
            [Transformer_block(dim=dim, num_heads=num_heads) for _ in range(tran_num)]
        )

    def forward(self, x):
        for trans in self.trans:
            x = trans(x) + x
        return x


# ======================== CNN 组件 ========================

class cnnBlcok(nn.Module):
    def __init__(self, in_channels=5, out_channels=45, is_change_scale=True):
        super(cnnBlcok, self).__init__()
        self.conv0 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=(3, 3), stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.conv1 = nn.Sequential(
            nn.Conv2d(out_channels + in_channels, out_channels, kernel_size=(3, 3), stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=(3, 3), stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=(3, 3), stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.downCh = nn.Conv2d(out_channels * 2, out_channels, kernel_size=(1, 1), stride=1, padding=0)
        self.fc = nn.Linear(out_channels * 5 * 5, 4)

    def forward(self, data):
        x = data
        # layer0
        resx = F.avg_pool2d(x, kernel_size=2)
        conx = self.conv0(x)
        x = torch.cat((conx, resx), dim=1)
        # layer1
        resx = F.avg_pool2d(conx, kernel_size=2)
        conx = self.conv1(x)
        x = torch.cat((conx, resx), dim=1)
        # layer2
        resx = F.avg_pool2d(conx, kernel_size=2)
        conx = self.conv2(x)
        x = torch.cat((conx, resx), dim=1)
        # layer3
        resx = F.avg_pool2d(conx, kernel_size=2)
        conx = self.conv3(x)
        x = torch.cat((conx, resx), dim=1)
        x = self.downCh(x)
        return x


# ======================== Model2 交叉注意力组件 ========================

class ScaledDotProductAttention(nn.Module):
    def __init__(self, n_head, d_k, dropout=0.):
        super(ScaledDotProductAttention, self).__init__()
        self.d_k = d_k
        self.n_head = n_head
        self.dropout = nn.Dropout(dropout)

    def forward(self, Q, K, V):
        scores = torch.matmul(Q, K.transpose(-1, -2)) / np.sqrt(self.d_k)
        attn = nn.Softmax(dim=-1)(scores)
        attn = self.dropout(attn)
        context = torch.matmul(attn, V)
        return context


class CrossAttention(nn.Module):
    def __init__(self, n_heads, d_model, d_k, d_v, dropout=0.):
        super(CrossAttention, self).__init__()
        self.n_heads = n_heads
        self.d_model = d_model
        self.d_k = d_k
        self.d_v = d_v
        self.dropout = nn.Dropout(dropout)
        self.W_Q = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.W_K = nn.Linear(d_model, d_k * n_heads, bias=False)
        self.W_V = nn.Linear(d_model, d_v * n_heads, bias=False)
        self.ScaledDotProductAttention = ScaledDotProductAttention(self.n_heads, self.d_k, dropout)
        self.fc = nn.Linear(n_heads * d_v, d_model, bias=False)
        nn.init.xavier_normal_(self.W_Q.weight)
        nn.init.xavier_normal_(self.W_K.weight)
        nn.init.xavier_normal_(self.W_V.weight)
        nn.init.xavier_normal_(self.fc.weight)

    def forward(self, input_Q, input_K, input_V):
        residual, batch_size = input_Q, input_Q.size(0)
        Q = self.W_Q(input_Q).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_K(input_K).view(batch_size, -1, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_V(input_V).view(batch_size, -1, self.n_heads, self.d_v).transpose(1, 2)
        context = self.ScaledDotProductAttention(Q, K, V)
        context = context.transpose(1, 2).reshape(batch_size, -1, self.n_heads * self.d_v)
        output = self.fc(context)
        output = self.dropout(output)
        return nn.LayerNorm(self.d_model, device=output.device)(output + residual)


class cnn_tran_fuse(nn.Module):
    def __init__(self, in_channels=5):
        super(cnn_tran_fuse, self).__init__()
        self.atten = CrossAttention(n_heads=5, d_model=45, d_k=9, d_v=9, dropout=0.)

    def forward(self, cnn, tran):
        b, c = cnn.shape[0], cnn.shape[1]
        cnn = cnn.view(b, c, -1).permute(0, 2, 1)
        tran = tran.view(b, c, -1).permute(0, 2, 1)
        x = self.atten(tran, cnn, cnn)
        x = x.view(x.shape[0], -1)
        return x


class region_att(nn.Module):
    def __init__(self, inchannel=512):
        super(region_att, self).__init__()
        self.linear = nn.Linear(inchannel, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        alph = self.linear(x)
        alph = self.sigmoid(alph)
        return alph


# ======================== 情绪分类模型 Model2 ========================

class Model2(nn.Module):
    def __init__(self, in_channels=5, num_class=4, num_sex_class=2, enable_multi_task=False):
        super(Model2, self).__init__()
        self.branches = 7
        self.out_channels = 45
        self.dim = 45
        self.num_heads = 5
        self.fuse_dim = 90
        self.enable_multi_task = enable_multi_task

        self.cnnblock = nn.ModuleList(
            [cnnBlcok(in_channels=in_channels, out_channels=self.out_channels, is_change_scale=True)
             for _ in range(self.branches)]
        )
        self.linear = nn.ModuleList(
            [nn.Linear(in_channels, self.dim) for _ in range(self.branches + 1)]
        )
        self.tranblock = nn.ModuleList(
            [Transformer_encoder(dim=self.dim, num_heads=self.num_heads, tran_num=3)
             for _ in range(self.branches)]
        )
        self.cnn_tran_fuse = nn.ModuleList(
            [cnn_tran_fuse(in_channels=self.out_channels) for _ in range(self.branches)]
        )
        self.potions = nn.ModuleList([PositionalEncoding1D(self.dim) for _ in range(self.branches)])
        self.linear2 = nn.ModuleList([
            nn.Sequential(nn.Linear(self.out_channels * 9, self.fuse_dim), nn.BatchNorm1d(self.fuse_dim)),
            nn.Sequential(nn.Linear(self.out_channels * 9, self.fuse_dim), nn.BatchNorm1d(self.fuse_dim)),
            nn.Sequential(nn.Linear(self.out_channels * 9, self.fuse_dim), nn.BatchNorm1d(self.fuse_dim)),
            nn.Sequential(nn.Linear(self.out_channels * 9, self.fuse_dim), nn.BatchNorm1d(self.fuse_dim)),
            nn.Sequential(nn.Linear(self.out_channels * 9, self.fuse_dim), nn.BatchNorm1d(self.fuse_dim)),
            nn.Sequential(nn.Linear(self.out_channels * 25, self.fuse_dim), nn.BatchNorm1d(self.fuse_dim)),
            nn.Sequential(nn.Linear(self.out_channels * 9, self.fuse_dim), nn.BatchNorm1d(self.fuse_dim)),
        ])
        self.region_alphes = nn.ModuleList(
            [region_att(self.fuse_dim) for _ in range(self.branches)]
        )
        self.region_beta = nn.ModuleList(
            [region_att(self.fuse_dim + self.fuse_dim) for _ in range(self.branches)]
        )
        self.fc = nn.Linear(self.fuse_dim * 2, num_class)
        if self.enable_multi_task:
            self.fc_sex = nn.Linear(self.fuse_dim * 2, num_sex_class)

    def _backbone_forward(self, data):
        """骨干网络前向传播，返回分类头前的 180 维特征 Fm"""
        keys = list(data.keys())
        branches = []
        for i in range(self.branches):
            cnnx = self.cnnblock[i](data[keys[i]])
            linear = self.linear[i](data[keys[i + self.branches]])
            tranx = self.tranblock[i](linear + self.potions[i](linear))
            sqrt_n = int(tranx.shape[1] ** 0.5)
            tranx = tranx.view(tranx.shape[0], sqrt_n, sqrt_n, -1).permute(0, 3, 1, 2)
            x = self.cnn_tran_fuse[i](cnnx, tranx)
            branches.append(self.linear2[i](x))

        # 第一层 region attention
        for i in range(self.branches):
            alph = self.region_alphes[i](branches[i])
            if i == 0:
                alphes = alph
            else:
                alphes = torch.cat((alphes, alph), dim=1)
        alphes_nor = F.softmax(alphes, dim=1)
        Fm = sum(branches[i] * alphes_nor[:, i:i+1] for i in range(self.branches))

        # 第二层 region attention
        for i in range(self.branches):
            branches[i] = torch.cat((branches[i], Fm), dim=1)
            beta = self.region_beta[i](branches[i])
            if i == 0:
                betas = beta
            else:
                betas = torch.cat((betas, beta), dim=1)
        beta_nor = F.softmax(betas, dim=1)
        Fm = sum(branches[i] * beta_nor[:, i:i+1] for i in range(self.branches))

        return Fm, alphes

    def forward(self, data):
        Fm, alphes = self._backbone_forward(data)
        x = self.fc(Fm)
        if self.enable_multi_task:
            x_sex = self.fc_sex(Fm)
            return x, x_sex, alphes
        else:
            return x, alphes

    def extract_features(self, data):
        """提取分类头前的 180 维特征"""
        Fm, _ = self._backbone_forward(data)
        return Fm


# ======================== 性别识别模型 ========================

class GenderCascadeFreqChannel(nn.Module):
    """级联模型: 频段→通道"""
    def __init__(self, n_channels=62, n_freq=5, d_model=64, nhead=4,
                 num_layers=2, dim_feedforward=128, unified_dim=180, dropout=0.3):
        super(GenderCascadeFreqChannel, self).__init__()
        self.freq_proj = nn.Linear(n_channels, d_model)
        self.freq_pos = nn.Parameter(torch.randn(1, n_freq, d_model))
        encoder_layer_freq = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True
        )
        self.freq_encoder = nn.TransformerEncoder(encoder_layer_freq, num_layers=3)
        self.channel_proj = nn.Linear(n_freq, d_model)
        self.channel_pos = nn.Parameter(torch.randn(1, d_model, d_model))
        encoder_layer_channel = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True
        )
        self.channel_encoder = nn.TransformerEncoder(encoder_layer_channel, num_layers=1)
        self.unified_proj = nn.Linear(d_model * d_model, unified_dim)
        self.classifier = nn.Sequential(
            nn.Linear(unified_dim, 64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def _backbone_forward(self, x):
        """骨干网络前向传播，返回 unified_proj 后的 180 维特征"""
        x = x.permute(0, 2, 1)
        x = self.freq_proj(x)
        x = x + self.freq_pos
        x = self.freq_encoder(x)
        x = x.permute(0, 2, 1)
        x = self.channel_proj(x)
        x = x + self.channel_pos
        x = self.channel_encoder(x)
        x = x.reshape(x.size(0), -1)
        x = self.unified_proj(x)
        return x

    def forward(self, x):
        feat = self._backbone_forward(x)
        return self.classifier(feat)

    def extract_features(self, x):
        """提取分类头前的 180 维特征"""
        return self._backbone_forward(x)
