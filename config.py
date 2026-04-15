class Config:
    """
    训练配置文件
    """
    
    # ==================== 双任务学习配置 ====================
    ENABLE_MULTI_TASK = True  # True: 双任务学习, False: 单任务学习
    
    # 损失函数方法: 'simple', 'init', 'prior', 'dynamic', 'generalized', 'grad_normalized'
    # 'simple': 简单加权平均 L = alpha1*L1 + alpha2*L2
    # 'init': 初始损失倒数权重 L = L1/L1_init + L2/L2_init
    # 'prior': 先验分布权重 L = L1/L1_prior + L2/L2_prior
    # 'dynamic': 动态权重调节 L = L1/L1_detach + L2/L2_detach
    # 'generalized': 广义平均损失 L = (L1^gamma + L2^gamma)^(1/gamma)
    # 'grad_normalized': 梯度归一化损失 L = L1/||g1|| + L2/||g2||
    LOSS_METHOD = 'simple'
    
    # 损失函数参数
    LOSS_ALPHA1 = 1.0  # 情绪任务权重（仅当method='simple'时有效）
    LOSS_ALPHA2 = 1.0  # 性别任务权重（仅当method='simple'时有效）
    LOSS_GAMMA = 2.0  # 广义平均超参数（仅当method='generalized'时有效）

    # ==================== 数据集配置 ====================
    NUM_EMOTION_CLASSES = 4  # 情绪类别数
    NUM_SEX_CLASSES = 2  # 性别类别数

    # ==================== 训练超参数 ====================
    BATCH_SIZE = 512
    LEARNING_RATE = 0.0008
    EPOCHS = 180
    DROP_RATE = 0
    NUM_WORKERS = 13  # DataLoader进程数，增大可提高GPU利用率
    
    # 学习率调度器配置
    USE_LR_SCHEDULER = False  # True: 使用余弦退火调度, False: 固定学习率
    T_MAX = 18  # 余弦退火周期（仅当USE_LR_SCHEDULER=True时有效）

    # ==================== 跨被试实验配置 ====================
    CROSS_SUBJECT_TYPE = 'loso'  # 'loso': Leave-One-Subject-Out, 'split': 固定划分
    CROSS_SUBJECT_TRAIN_SUBJECTS = list(range(1, 11))  # 固定划分时的训练受试者（仅当type='split'时有效）
    CROSS_SUBJECT_TEST_SUBJECTS = list(range(11, 16))  # 固定划分时的测试受试者（仅当type='split'时有效）