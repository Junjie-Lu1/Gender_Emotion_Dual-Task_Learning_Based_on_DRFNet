import os

class Config:
    # 路径（相对于方法文件夹）
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'datasets', 'SEED-IV', 'eeg_feature_smooth')
    emotion_weight_dir = os.path.join(os.path.dirname(__file__), '..', 'Pro_log_cross_subject_fixed_SigleTask')
    gender_weight_dir = os.path.join(os.path.dirname(__file__), '..', 'EEGgender', 'transformer_feq_channel', 'weight')
    log_dir = os.path.join(os.path.dirname(__file__), 'logs')
    weight_dir = os.path.join(os.path.dirname(__file__), 'weights')

    # Session 配置（列表形式，支持单session或多session组合）
    sessions = [1]          # 可改为 [1, 2, 3] 使用全部session

    # 训练超参数
    batch_size = 64
    lr = 0.0008
    weight_decay = 1e-3
    epochs = 100
    num_workers = 4         # Windows 兼容
    random_seed = 42
