"""
方法 3：类残差连接融合 — LOSO 训练脚本
入口文件，执行 15 折留一被试交叉验证。
"""

import os
import sys
import time
import logging
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from config import Config
from models import Model2, GenderCascadeFreqChannel
from data_loader import get_fusion_dataloader
from fusion_model import ResidualFusion


# ======================== 工具函数 ========================

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def setup_logger(log_dir, log_name='train'):
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    for h in logger.handlers[:]:
        logger.removeHandler(h)
    formatter = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(formatter)
    logger.addHandler(console)
    fh = logging.FileHandler(os.path.join(log_dir, f'{log_name}.log'), mode='a', encoding='utf-8')
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    return logger


# ======================== 权重查找 ========================

def find_emotion_weight(test_subject, weight_dir):
    """查找情绪模型权重文件"""
    train_subjects = [s for s in range(1, 16) if s != test_subject]
    filename = f"best_model_train{train_subjects}_test{[test_subject]}_session1.pth"
    path = os.path.join(weight_dir, filename)
    if os.path.exists(path):
        return path
    for f in os.listdir(weight_dir):
        if f"_test[{test_subject}]_session1.pth" in f:
            return os.path.join(weight_dir, f)
    raise FileNotFoundError(f"找不到 test_subject={test_subject} 的情绪模型权重，目录: {weight_dir}")


def find_gender_weight(test_subject, weight_dir):
    """查找性别模型权重文件"""
    path = os.path.join(weight_dir, f"best_model_test_subject_{test_subject}.pth")
    if os.path.exists(path):
        return path
    raise FileNotFoundError(f"找不到 test_subject={test_subject} 的性别模型权重，目录: {weight_dir}")


# ======================== 模型加载与冻结 ========================

def load_and_freeze_emotion_model(weight_path, device):
    """加载情绪模型并冻结所有参数"""
    model = Model2(enable_multi_task=False)
    state_dict = torch.load(weight_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def load_and_freeze_gender_model(weight_path, device):
    """加载性别模型并冻结所有参数"""
    model = GenderCascadeFreqChannel(
        n_channels=62, n_freq=5, d_model=45, nhead=5,
        num_layers=2, dim_feedforward=128, unified_dim=180, dropout=0.3
    )
    state_dict = torch.load(weight_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


# ======================== 单折训练 ========================

def train_single_fold(fusion_model, train_loader, test_loader, device, config, fold_idx):
    """训练单折，返回 best_test_acc"""
    trainable_params = [p for p in fusion_model.parameters() if p.requires_grad]
    optimizer = optim.Adam(trainable_params, lr=config.lr, weight_decay=config.weight_decay)
    criterion = nn.CrossEntropyLoss()

    # ========== Epoch 0: 训练前先评估初始状态 ==========
    fusion_model.eval()
    test_correct = 0
    test_total = 0
    with torch.no_grad():
        for emotion_data, gender_data, labels in test_loader:
            emotion_data = {k: v.to(device) for k, v in emotion_data.items()}
            gender_data = gender_data.to(device)
            labels = labels.to(device)
            logits = fusion_model(emotion_data, gender_data)
            test_correct += (logits.argmax(1) == labels).sum().item()
            test_total += labels.size(0)
    
    init_acc = test_correct / test_total
    best_acc = init_acc
    best_epoch = 0
    best_state = {k: v.cpu().clone() for k, v in fusion_model.state_dict().items()}
    
    res_w = fusion_model.get_residual_weight()
    logging.info(
        f"Fold {fold_idx:2d} Epoch   0/{config.epochs} "
        f"[初始状态] test_acc: {init_acc:.4f}, res_w: {res_w:.4f}"
    )

    for epoch in range(config.epochs):
        # ---------- 训练 ----------
        fusion_model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for emotion_data, gender_data, labels in train_loader:
            emotion_data = {k: v.to(device) for k, v in emotion_data.items()}
            gender_data = gender_data.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = fusion_model(emotion_data, gender_data)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_correct += (logits.argmax(1) == labels).sum().item()
            train_total += labels.size(0)

        train_loss /= len(train_loader)
        train_acc = train_correct / train_total

        # ---------- 测试 ----------
        fusion_model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0

        with torch.no_grad():
            for emotion_data, gender_data, labels in test_loader:
                emotion_data = {k: v.to(device) for k, v in emotion_data.items()}
                gender_data = gender_data.to(device)
                labels = labels.to(device)

                logits = fusion_model(emotion_data, gender_data)
                loss = criterion(logits, labels)

                test_loss += loss.item()
                test_correct += (logits.argmax(1) == labels).sum().item()
                test_total += labels.size(0)

        test_loss /= len(test_loader)
        test_acc = test_correct / test_total

        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch + 1
            best_state = {k: v.cpu().clone() for k, v in fusion_model.state_dict().items()}

        res_w = fusion_model.get_residual_weight()
        logging.info(
            f"Fold {fold_idx:2d} Epoch {epoch+1:3d}/{config.epochs} "
            f"train_loss: {train_loss:.4f}, train_acc: {train_acc:.4f}, "
            f"test_loss: {test_loss:.4f}, test_acc: {test_acc:.4f}, "
            f"best_acc: {best_acc:.4f}, res_w: {res_w:.4f}"
        )

        if test_acc > 0.9999:
            logging.info(f"Fold {fold_idx}: 早停 epoch {epoch+1} (acc=1.0)")
            break

    return best_acc, best_epoch, best_state


# ======================== 主函数 ========================

def main():
    seed_everything(Config.random_seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger = setup_logger(Config.log_dir, 'method3_residual')

    logging.info("=" * 60)
    logging.info("方法 3：类残差连接融合 — LOSO 交叉验证")
    logging.info("=" * 60)
    logging.info(f"Device: {device}")
    logging.info(f"Sessions: {Config.sessions}")
    logging.info(f"Batch size: {Config.batch_size}, LR: {Config.lr}, Epochs: {Config.epochs}")

    all_subjects = list(range(1, 16))
    all_results = []
    start_time = time.time()

    for test_subject in all_subjects:
        train_subjects = [s for s in all_subjects if s != test_subject]
        logging.info(f"\n--- Fold {test_subject}/15: test_subject={test_subject} ---")

        # 加载冻结模型
        emo_weight = find_emotion_weight(test_subject, Config.emotion_weight_dir)
        gen_weight = find_gender_weight(test_subject, Config.gender_weight_dir)
        logging.info(f"Emotion weight: {os.path.basename(emo_weight)}")
        logging.info(f"Gender  weight: {os.path.basename(gen_weight)}")

        emotion_model = load_and_freeze_emotion_model(emo_weight, device)
        gender_model = load_and_freeze_gender_model(gen_weight, device)

        # 创建融合模型
        fusion_model = ResidualFusion(emotion_model, gender_model).to(device)
        trainable_count = sum(p.numel() for p in fusion_model.parameters() if p.requires_grad)
        logging.info(f"可训练参数: {trainable_count}")

        # 加载数据
        train_loader, test_loader = get_fusion_dataloader(
            Config.data_dir, train_subjects, [test_subject], Config.sessions,
            batch_size=Config.batch_size, num_workers=Config.num_workers
        )
        logging.info(f"训练样本: {len(train_loader.dataset)}, 测试样本: {len(test_loader.dataset)}")

        # 训练
        best_acc, best_epoch, best_state = train_single_fold(
            fusion_model, train_loader, test_loader, device, Config, test_subject
        )

        # 保存最佳权重
        os.makedirs(Config.weight_dir, exist_ok=True)
        save_path = os.path.join(Config.weight_dir, f"best_fold_{test_subject}.pth")
        if best_state is not None:
            torch.save(best_state, save_path)

        res_w = fusion_model.get_residual_weight()
        all_results.append({
            'test_subject': test_subject,
            'best_acc': best_acc,
            'best_epoch': best_epoch,
            'residual_weight': res_w,
        })
        logging.info(f"Fold {test_subject} 完成: best_acc={best_acc:.4f} @ epoch {best_epoch}, res_w={res_w:.4f}")

        # 释放内存
        del fusion_model, emotion_model, gender_model, train_loader, test_loader
        torch.cuda.empty_cache()

    # ======================== 结果汇总 ========================
    elapsed = time.time() - start_time
    accs = [r['best_acc'] for r in all_results]
    mean_acc = np.mean(accs)
    std_acc = np.std(accs)

    logging.info("\n" + "=" * 60)
    logging.info("类残差连接融合 LOSO 结果汇总")
    logging.info("=" * 60)
    for r in all_results:
        logging.info(f"  Subject {r['test_subject']:2d}: acc={r['best_acc']:.4f}, epoch={r['best_epoch']}, res_w={r['residual_weight']:.4f}")
    logging.info(f"\nMean Acc: {mean_acc:.4f} +/- {std_acc:.4f}")
    logging.info(f"Max: {np.max(accs):.4f}, Min: {np.min(accs):.4f}")
    logging.info(f"总耗时: {elapsed:.1f}s ({elapsed/60:.1f}min)")
    acc_str = ", ".join([f"{a:.4f}" for a in accs])
    logging.info(f"各折准确率: [{acc_str}]")


if __name__ == '__main__':
    main()
