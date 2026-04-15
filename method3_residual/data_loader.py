"""
统一数据加载器：同时为情绪模型和性别模型准备各自格式的数据。
- 情绪模型：标准化 + 7 脑区图像 + 7 Transformer 特征
- 性别模型：原始 (62, 5) DE 特征
"""

import os
import numpy as np
import torch
import scipy.io
from scipy.ndimage import zoom
from torch.utils.data import Dataset, DataLoader


# ======================== 标签与被试信息 ========================

SESSION_LABELS = [
    [1, 2, 3, 0, 2, 0, 0, 1, 0, 1, 2, 1, 1, 1, 2, 3, 2, 2, 3, 3, 0, 3, 0, 3],  # session 1
    [2, 1, 3, 0, 0, 2, 0, 2, 3, 3, 2, 3, 2, 0, 1, 1, 2, 1, 0, 3, 0, 1, 3, 1],  # session 2
    [1, 2, 2, 1, 3, 3, 3, 1, 1, 2, 1, 0, 2, 3, 3, 0, 2, 3, 0, 0, 2, 0, 1, 0],  # session 3
]

SUBJECT_GENDER = {
    1: 0, 2: 0, 3: 1, 4: 1, 5: 1,
    6: 0, 7: 0, 8: 1, 9: 1, 10: 1,
    11: 1, 12: 0, 13: 0, 14: 1, 15: 1,
}

# ======================== 脑区通道分组 ========================

CHANNEL_GROUPS = {
    'group1': [2, 1, 3, 4, 63, 5, 60, 61, 62],
    'group2': [6, 7, 8, 15, 16, 17, 24, 25, 26],
    'group3': [24, 25, 26, 33, 34, 35, 42, 43, 44],
    'group4': [12, 13, 14, 21, 22, 23, 30, 31, 32],
    'group5': [30, 31, 32, 39, 40, 41, 48, 49, 50],
    'group6': [8, 9, 10, 11, 12, 17, 18, 19, 20, 21,
               26, 27, 28, 29, 30, 35, 36, 37, 38, 39,
               44, 45, 46, 47, 48],
    'group7': [51, 52, 53, 54, 55, 56, 57, 58, 59],
}


# ======================== 数据预处理工具 ========================

def standardize(x):
    """逐样本标准化: (x - mean) / std"""
    return (x - x.mean()) / x.std()


def get_tran_feature(x, channel_selected):
    """
    为 Transformer 分支提取通道特征。
    x: (62, 5) 已标准化
    返回: (len(channel_selected), 5)
    """
    d = torch.zeros(1, 5)
    x = torch.cat((x, d), dim=0)  # (63, 5) 用于通道 63 的 padding
    indices = [c - 1 for c in channel_selected]
    return x[indices, :]


def get_region_image(x, channel_selected):
    """
    将 9 个通道排列为 3x3 网格, zoom 到 48x48。
    x: (62, 5) 已标准化
    返回: (5, 48, 48)
    """
    d = torch.zeros(1, 5)
    x = torch.cat((x, d), dim=0)
    cs = channel_selected.copy()
    if len(cs) < 9:
        cs.extend([63] * (9 - len(cs)))
    image = torch.zeros(5, 3, 3)
    for i in range(5):
        image[i, 0, 0] = x[cs[0] - 1, i]
        image[i, 0, 1] = x[cs[1] - 1, i]
        image[i, 0, 2] = x[cs[2] - 1, i]
        image[i, 1, 0] = x[cs[3] - 1, i]
        image[i, 1, 1] = x[cs[4] - 1, i]
        image[i, 1, 2] = x[cs[5] - 1, i]
        image[i, 2, 0] = x[cs[6] - 1, i]
        image[i, 2, 1] = x[cs[7] - 1, i]
        image[i, 2, 2] = x[cs[8] - 1, i]
    image = zoom(image.numpy(), (1, 48 / 3, 48 / 3), order=1)
    return torch.from_numpy(image)


def get_region_image_big(x, channel_selected):
    """
    将 25 个通道排列为 5x5 网格, zoom 到 80x80。
    x: (62, 5) 已标准化
    返回: (5, 80, 80)
    """
    image = torch.zeros(5, 5, 5)
    for i in range(5):
        for row in range(5):
            for col in range(5):
                idx = row * 5 + col
                image[i, row, col] = x[channel_selected[idx] - 1, i]
    image = zoom(image.numpy(), (1, 80 / 5, 80 / 5), order=1)
    return torch.from_numpy(image)


def build_emotion_sample(x_de_std):
    """
    从标准化后的 (62, 5) 特征构建情绪模型输入字典。
    返回: dict with 14 keys (region1-7, tran_fea1-7)
    """
    groups = CHANNEL_GROUPS
    sample = {
        'region1': get_region_image(x_de_std, groups['group1']),
        'region2': get_region_image(x_de_std, groups['group2']),
        'region3': get_region_image(x_de_std, groups['group3']),
        'region4': get_region_image(x_de_std, groups['group4']),
        'region5': get_region_image(x_de_std, groups['group5']),
        'region6': get_region_image_big(x_de_std, groups['group6']),
        'region7': get_region_image((x_de_std), groups['group7']),
        'tran_fea1': get_tran_feature(x_de_std, groups['group1']),
        'tran_fea2': get_tran_feature(x_de_std, groups['group2']),
        'tran_fea3': get_tran_feature(x_de_std, groups['group3']),
        'tran_fea4': get_tran_feature(x_de_std, groups['group4']),
        'tran_fea5': get_tran_feature(x_de_std, groups['group5']),
        'tran_fea6': get_tran_feature(x_de_std, groups['group6']),
        'tran_fea7': get_tran_feature(x_de_std, groups['group7']),
    }
    return sample


# ======================== 数据集 ========================

class FusionDataset(Dataset):
    """
    融合训练数据集：同时提供情绪模型和性别模型所需格式的数据。

    Args:
        data_dir: SEED-IV eeg_feature_smooth 根目录
        subjects: 使用的被试列表
        sessions: 使用的 session 列表, 如 [1] 或 [1,2,3]
    """

    def __init__(self, data_dir, subjects, sessions):
        super().__init__()
        self.emotion_samples = []   # list of dict (14 keys)
        self.gender_samples = []    # list of tensor (62, 5)
        self.emotion_labels = []    # list of int 0-3
        self._load_data(data_dir, subjects, sessions)

    def _load_data(self, data_dir, subjects, sessions):
        for session_num in sessions:
            session_dir = os.path.join(data_dir, str(session_num))
            session_label = SESSION_LABELS[session_num - 1]

            for subj_num in subjects:
                # 查找该被试的 mat 文件
                subj_file_name = None
                for f in os.listdir(session_dir):
                    if int(f.split("_")[0]) == subj_num:
                        subj_file_name = f
                        break
                if subj_file_name is None:
                    continue
                file_path = os.path.join(session_dir, subj_file_name)

                for trial in range(24):
                    X_de = scipy.io.loadmat(file_path)[f'de_LDS{trial + 1}']
                    emotion_label = int(session_label[trial])

                    for t in range(X_de.shape[1]):
                        x_raw = torch.tensor(X_de[:, t, :]).float()  # (62, 5) 原始

                        # 情绪模型：标准化 + 脑区图像/Transformer特征
                        x_std = standardize(x_raw)
                        emotion_sample = build_emotion_sample(x_std)

                        # 性别模型：原始特征
                        gender_sample = x_raw  # (62, 5)

                        self.emotion_samples.append(emotion_sample)
                        self.gender_samples.append(gender_sample)
                        self.emotion_labels.append(emotion_label)

    def __len__(self):
        return len(self.emotion_labels)

    def __getitem__(self, idx):
        return self.emotion_samples[idx], self.gender_samples[idx], self.emotion_labels[idx]


def get_fusion_dataloader(data_dir, train_subjects, test_subjects, sessions,
                          batch_size=512, num_workers=0):
    """返回 (train_loader, test_loader)"""
    train_dataset = FusionDataset(data_dir, train_subjects, sessions)
    test_dataset = FusionDataset(data_dir, test_subjects, sessions)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, drop_last=False)
    return train_loader, test_loader
