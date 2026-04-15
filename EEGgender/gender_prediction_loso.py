"""
SEED-IV Gender Prediction - Leave-One-Subject-Out (LOSO) Cross-Validation
Author: Adapted for SEED-IV dataset
Sample format: 时间点展开（与data_input_cross_subject一致）
数据划分: 留一被试交叉验证
"""

import os
import sys
import logging
import time
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from scipy.io import loadmat
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from subject_gender import SUBJECT_GENDER
from config import Config

os.makedirs('gender_results', exist_ok=True)

def setup_logger(config, log_name='loso'):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    formatter = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    if config.log_to_file:
        os.makedirs(config.log_dir, exist_ok=True)
        log_file = os.path.join(config.log_dir, f'{log_name}.log')
        file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logging.info(f"Log file: {log_file} (append mode)")
    
    return logger

DATE_DICT = {
    '1': ['20160518', '20161125', '20161126'],
    '2': ['20150915', '20150920', '20151012'],
    '3': ['20150919', '20151018', '20151101'],
    '4': ['20151111', '20151118', '20151123'],
    '5': ['20160406', '20160413', '20160420'],
    '6': ['20150507', '20150511', '20150512'],
    '7': ['20150715', '20150717', '20150721'],
    '8': ['20151103', '20151110', '20151117'],
    '9': ['20151028', '20151119', '20151209'],
    '10': ['20151014', '20151021', '20151023'],
    '11': ['20150916', '20150921', '20151011'],
    '12': ['20150725', '20150804', '20150807'],
    '13': ['20151115', '20151125', '20161130'],
    '14': ['20151205', '20151208', '20151215'],
    '15': ['20150508', '20150514', '20150527']
}


def load_seediv_data_expanded(base_path, subjects=None, sessions=['1', '2', '3'], 
                               feature_key='de_LDS'):
    if subjects is None:
        subjects = list(range(1, 16))
    
    all_features = []
    all_gender_labels = []
    all_subject_ids = []
    
    for subject in subjects:
        gender = SUBJECT_GENDER[subject]
        
        for sess_idx, sess in enumerate(sessions):
            session_date = DATE_DICT[str(subject)][int(sess) - 1]
            file_path = os.path.join(base_path, 'eeg_feature_smooth', 
                                     sess, f'{subject}_{session_date}.mat')
            
            if not os.path.exists(file_path):
                logging.warning(f"Warning: {file_path} not found, skipping...")
                continue
            
            mat_data = loadmat(file_path)
            
            for trial in range(24):
                feature_name = f'{feature_key}{trial + 1}'
                if feature_name not in mat_data:
                    continue
                
                feature = mat_data[feature_name]
                T = feature.shape[1]
                
                for t in range(T):
                    x_t = feature[:, t, :]
                    all_features.append(x_t)
                    all_gender_labels.append(gender)
                    all_subject_ids.append(subject)
    
    return (np.array(all_features, dtype=np.float32), 
            np.array(all_gender_labels), 
            np.array(all_subject_ids))


class GenderMLP(nn.Module):
    def __init__(self, input_size, hidden_dim, unified_dim=180, dropout=0.3):
        super(GenderMLP, self).__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_size, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ELU(),
            nn.Dropout(dropout)
        )
        self.unified_proj = nn.Linear(hidden_dim // 2, unified_dim)
        self.classifier = nn.Sequential(
            nn.Linear(unified_dim, 64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        x = self.feature_extractor(x)
        x = self.unified_proj(x)
        x = self.classifier(x)
        return x


class GenderCNN(nn.Module):
    def __init__(self, unified_dim=180, dropout=0.3):
        super(GenderCNN, self).__init__()
        
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ELU(),
            nn.Dropout2d(dropout)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ELU(),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ELU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        self.unified_proj = nn.Linear(128, unified_dim)
        self.classifier = nn.Sequential(
            nn.Linear(unified_dim, 64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)
        x = self.unified_proj(x)
        x = self.classifier(x)
        return x


class GenderTransformer(nn.Module):
    def __init__(self, n_channels=62, n_freq=5, d_model=64, nhead=4, 
                 num_layers=2, dim_feedforward=128, unified_dim=180, dropout=0.3):
        super(GenderTransformer, self).__init__()
        
        self.input_proj = nn.Linear(n_channels, d_model)
        self.pos_encoder = nn.Parameter(torch.randn(1, n_freq, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.unified_proj = nn.Linear(d_model * n_freq, unified_dim)
        self.classifier = nn.Sequential(
            nn.Linear(unified_dim, 64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.input_proj(x)
        x = x + self.pos_encoder
        x = self.transformer_encoder(x)
        x = x.reshape(x.size(0), -1)
        x = self.unified_proj(x)
        x = self.classifier(x)
        return x


class GenderTransformerChannel(nn.Module):
    def __init__(self, n_channels=62, n_freq=5, d_model=64, nhead=4, 
                 num_layers=2, dim_feedforward=128, unified_dim=180, dropout=0.3):
        super(GenderTransformerChannel, self).__init__()
        
        self.input_proj = nn.Linear(n_freq, d_model)
        self.pos_encoder = nn.Parameter(torch.randn(1, n_channels, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.unified_proj = nn.Linear(d_model * n_channels, unified_dim)
        self.classifier = nn.Sequential(
            nn.Linear(unified_dim, 64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        x = self.input_proj(x)
        x = x + self.pos_encoder
        x = self.transformer_encoder(x)
        x = x.reshape(x.size(0), -1)
        x = self.unified_proj(x)
        x = self.classifier(x)
        return x


class GenderCascadeFreqChannel(nn.Module):
    def __init__(self, n_channels=62, n_freq=5, d_model=64, nhead=4, 
                 num_layers=2, dim_feedforward=128, unified_dim=180, dropout=0.3):
        super(GenderCascadeFreqChannel, self).__init__()
        
        self.freq_proj = nn.Linear(n_channels, d_model)
        self.freq_pos = nn.Parameter(torch.randn(1, n_freq, d_model))
        encoder_layer_freq = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True
        )
        self.freq_encoder = nn.TransformerEncoder(encoder_layer_freq, num_layers=num_layers)
        
        self.channel_proj = nn.Linear(n_freq, d_model)
        self.channel_pos = nn.Parameter(torch.randn(1, d_model, d_model))
        encoder_layer_channel = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True
        )
        self.channel_encoder = nn.TransformerEncoder(encoder_layer_channel, num_layers=num_layers)
        
        self.unified_proj = nn.Linear(d_model * d_model, unified_dim)
        self.classifier = nn.Sequential(
            nn.Linear(unified_dim, 64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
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
        x = self.classifier(x)
        return x


class GenderCascadeChannelFreq(nn.Module):
    def __init__(self, n_channels=62, n_freq=5, d_model=64, nhead=4, 
                 num_layers=2, dim_feedforward=128, unified_dim=180, dropout=0.3):
        super(GenderCascadeChannelFreq, self).__init__()
        
        self.channel_proj = nn.Linear(n_freq, d_model)
        self.channel_pos = nn.Parameter(torch.randn(1, n_channels, d_model))
        encoder_layer_channel = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True
        )
        self.channel_encoder = nn.TransformerEncoder(encoder_layer_channel, num_layers=num_layers)
        
        self.freq_proj = nn.Linear(n_channels, d_model)
        self.freq_pos = nn.Parameter(torch.randn(1, d_model, d_model))
        encoder_layer_freq = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True
        )
        self.freq_encoder = nn.TransformerEncoder(encoder_layer_freq, num_layers=num_layers)
        
        self.unified_proj = nn.Linear(d_model * d_model, unified_dim)
        self.classifier = nn.Sequential(
            nn.Linear(unified_dim, 64),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        x = self.channel_proj(x)
        x = x + self.channel_pos
        x = self.channel_encoder(x)
        
        x = x.permute(0, 2, 1)
        x = self.freq_proj(x)
        x = x + self.freq_pos
        x = self.freq_encoder(x)
        
        x = x.reshape(x.size(0), -1)
        x = self.unified_proj(x)
        x = self.classifier(x)
        return x


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def train_model_loso(model, train_loader, test_loader, criterion, optimizer, 
                     device, config, exp_name, fold_idx, total_folds):
    best_val_acc = 0.0
    early_stop = False
    
    for epoch in range(config.epochs):
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs.squeeze(), y_batch.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        
        model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch = X_batch.to(device)
                outputs = model(X_batch)
                preds = (outputs.squeeze() > 0.5).float()
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y_batch.numpy())
        
        val_acc = accuracy_score(all_labels, all_preds)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
        
        progress = (epoch + 1) / config.epochs * 100
        bar_len = 20
        filled_len = int(bar_len * (epoch + 1) // config.epochs)
        bar = '█' * filled_len + '░' * (bar_len - filled_len)
        print(f"\r  [{exp_name}] Fold {fold_idx}/{total_folds} Epoch {epoch+1}/{config.epochs} {bar} {progress:.0f}% | Loss: {train_loss:.4f} | Acc: {val_acc:.4f} | Best: {best_val_acc:.4f}", end='')
        
        if best_val_acc >= 1.0:
            print()
            logging.info(f"  [{exp_name}] Fold {fold_idx}: Early stop at epoch {epoch+1} (Best Acc = 1.0)")
            early_stop = True
            break
    
    if not early_stop:
        print()
    return best_val_acc


if __name__ == "__main__":
    logger = setup_logger(Config, 'gender_prediction_loso')
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")
    
    Config.display()
    
    base_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'SEED-IV')
    
    logging.info("\n加载数据（时间点展开）...")
    features, gender_labels, subject_ids = load_seediv_data_expanded(base_path)
    
    logging.info(f"总样本数: {len(features)}")
    logging.info(f"特征形状: {features.shape}  (N, 62, 5)")
    logging.info(f"性别分布 - Male: {np.sum(gender_labels==0)}, Female: {np.sum(gender_labels==1)}")
    
    n_samples = len(features)
    n_features = 62 * 5
    
    unique_subjects = np.unique(subject_ids)
    total_folds = len(unique_subjects)
    
    logging.info(f"\n留一被试交叉验证 (LOSO): {total_folds} 折")
    
    features_flat = features.reshape(n_samples, -1)
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features_flat)
    
    results = {name: [] for name in ['MLP', 'CNN', 'Transformer_Freq', 'Transformer_Channel', 
                                      'Cascade_Freq_Channel', 'Cascade_Channel_Freq']}
    criterion = nn.BCELoss()
    
    experiments = [
        ('MLP', 'MLP (展平特征)', True),
        ('CNN', 'CNN (62x5图像)', False),
        ('Transformer_Freq', 'Transformer (频段序列)', False),
        ('Transformer_Channel', 'Transformer (通道序列)', False),
        ('Cascade_Freq_Channel', 'Cascade (频段→通道)', False),
        ('Cascade_Channel_Freq', 'Cascade (通道→频段)', False)
    ]
    
    for exp_idx, (exp_name, exp_desc, use_flat) in enumerate(experiments, 1):
        logging.info("\n" + "="*70)
        logging.info(f"Experiment {exp_idx}/6: {exp_desc}")
        logging.info("="*70)
        
        exp_start_time = time.time()
        
        first_model = None
        for fold_idx, test_subject in enumerate(unique_subjects, 1):
            test_mask = subject_ids == test_subject
            train_mask = subject_ids != test_subject
            
            train_idx = np.where(train_mask)[0]
            test_idx = np.where(test_mask)[0]
            
            gender_label = SUBJECT_GENDER[test_subject]
            gender_str = "Male" if gender_label == 0 else "Female"
            
            if use_flat:
                X_train = torch.FloatTensor(features_scaled[train_idx])
                y_train = torch.FloatTensor(gender_labels[train_idx])
                X_test = torch.FloatTensor(features_scaled[test_idx])
                y_test = torch.FloatTensor(gender_labels[test_idx])
                
                train_loader = DataLoader(TensorDataset(X_train, y_train), 
                                          batch_size=Config.batch_size, shuffle=True)
                test_loader = DataLoader(TensorDataset(X_test, y_test), 
                                         batch_size=Config.batch_size, shuffle=False)
            else:
                X_train_raw = torch.FloatTensor(features[train_idx])
                y_train_raw = torch.FloatTensor(gender_labels[train_idx])
                X_test_raw = torch.FloatTensor(features[test_idx])
                y_test_raw = torch.FloatTensor(gender_labels[test_idx])
                
                train_loader = DataLoader(TensorDataset(X_train_raw, y_train_raw), 
                                          batch_size=Config.batch_size, shuffle=True)
                test_loader = DataLoader(TensorDataset(X_test_raw, y_test_raw), 
                                         batch_size=Config.batch_size, shuffle=False)
            
            if exp_name == 'MLP':
                model = GenderMLP(input_size=n_features, hidden_dim=Config.fc_hidden_dim_large, 
                                  unified_dim=Config.unified_dim, dropout=Config.dropout).to(device)
            elif exp_name == 'CNN':
                model = GenderCNN(unified_dim=Config.unified_dim, dropout=Config.dropout).to(device)
            elif exp_name == 'Transformer_Freq':
                model = GenderTransformer(
                    d_model=Config.transformer_d_model,
                    nhead=Config.transformer_nhead,
                    num_layers=Config.transformer_num_layers,
                    dim_feedforward=Config.transformer_dim_feedforward,
                    unified_dim=Config.unified_dim,
                    dropout=Config.dropout
                ).to(device)
            elif exp_name == 'Transformer_Channel':
                model = GenderTransformerChannel(
                    d_model=Config.transformer_d_model,
                    nhead=Config.transformer_nhead,
                    num_layers=Config.transformer_num_layers,
                    dim_feedforward=Config.transformer_dim_feedforward,
                    unified_dim=Config.unified_dim,
                    dropout=Config.dropout
                ).to(device)
            elif exp_name == 'Cascade_Freq_Channel':
                model = GenderCascadeFreqChannel(
                    d_model=Config.cascade_d_model,
                    nhead=Config.cascade_nhead,
                    num_layers=Config.cascade_num_layers,
                    dim_feedforward=Config.cascade_dim_feedforward,
                    unified_dim=Config.unified_dim,
                    dropout=Config.dropout
                ).to(device)
            elif exp_name == 'Cascade_Channel_Freq':
                model = GenderCascadeChannelFreq(
                    d_model=Config.cascade_d_model,
                    nhead=Config.cascade_nhead,
                    num_layers=Config.cascade_num_layers,
                    dim_feedforward=Config.cascade_dim_feedforward,
                    unified_dim=Config.unified_dim,
                    dropout=Config.dropout
                ).to(device)
            
            if first_model is None:
                first_model = model
                num_params = count_parameters(model)
                logging.info(f"  模型参数量: {num_params:,}")
            
            optimizer = optim.Adam(model.parameters(), lr=Config.learning_rate, weight_decay=Config.weight_decay)
            best_acc = train_model_loso(model, train_loader, test_loader, criterion, optimizer, 
                                        device, Config, exp_name, fold_idx, total_folds)
            results[exp_name].append(best_acc)
        
        exp_end_time = time.time()
        exp_duration = exp_end_time - exp_start_time
        
        mean_acc = np.mean(results[exp_name])
        std_acc = np.std(results[exp_name])
        max_acc = np.max(results[exp_name])
        min_acc = np.min(results[exp_name])
        logging.info(f"\n  {exp_name} 完成:")
        logging.info(f"    Mean Acc = {mean_acc:.4f} ± {std_acc:.4f}, Max = {max_acc:.4f}, Min = {min_acc:.4f}")
        logging.info(f"    耗时: {exp_duration:.2f} 秒 ({exp_duration/60:.2f} 分钟)")
    
    logging.info("\n" + "="*70)
    logging.info("LOSO CROSS-VALIDATION RESULTS SUMMARY")
    logging.info("="*70)
    
    for model_name, accs in results.items():
        mean_acc = np.mean(accs)
        std_acc = np.std(accs)
        max_acc = np.max(accs)
        min_acc = np.min(accs)
        logging.info(f"{model_name}: Mean = {mean_acc:.4f} ± {std_acc:.4f}, Max = {max_acc:.4f}, Min = {min_acc:.4f}")
    
    logging.info("\n详细结果 (每折准确率):")
    for model_name, accs in results.items():
        acc_str = ", ".join([f"{a:.4f}" for a in accs])
        logging.info(f"{model_name}: [{acc_str}]")
