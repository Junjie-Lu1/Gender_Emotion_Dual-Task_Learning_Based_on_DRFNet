import torch
import torch.nn as nn
import numpy as np
import os
import re
from glob import glob
from tqdm import tqdm

from model import Model2
from data_input_cross_subject import getloader_cross_subject
from config import Config


def find_data_dir():
    """查找数据目录"""
    search_paths = [
        "./datasets/SEED-IV/eeg_feature_smooth/",
        "../datasets/SEED-IV/eeg_feature_smooth/",
        "../../datasets/SEED-IV/eeg_feature_smooth/",
        "../../../datasets/SEED-IV/eeg_feature_smooth/",
    ]
    
    for path in search_paths:
        if os.path.exists(path):
            return path
    
    raise FileNotFoundError("Cannot find SEED-IV dataset directory!")

data_dir = find_data_dir()
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
print(f"Data directory: {data_dir}")


def extract_best_epoch_from_log(log_file_path):
    """从日志文件中提取最佳epoch"""
    best_epoch = 0
    with open(log_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if 'best_epoch:' in line:
                match = re.search(r'best_epoch:\s*(\d+)', line)
                if match:
                    epoch = int(match.group(1))
                    if epoch > best_epoch:
                        best_epoch = epoch
    return best_epoch


def extract_model_info_from_folder(folder_name):
    """从文件夹名称提取模型信息"""
    if 'MultiTask' in folder_name:
        enable_multi_task = True
    else:
        enable_multi_task = False
    
    if '8label' in folder_name:
        num_classes = 8
        is_coupled = True
    else:
        num_classes = 4
        is_coupled = False
    
    if 'simple' in folder_name:
        loss_method = 'simple'
    elif 'init' in folder_name:
        loss_method = 'init'
    elif 'prior' in folder_name:
        loss_method = 'prior'
    elif 'dynamic' in folder_name:
        loss_method = 'dynamic'
    elif 'generalized' in folder_name:
        loss_method = 'generalized'
    elif 'grad_normalized' in folder_name:
        loss_method = 'grad_normalized'
    elif 'SigleTask' in folder_name:
        loss_method = 'single'
    else:
        loss_method = 'simple'
    
    return enable_multi_task, loss_method, num_classes, is_coupled


def get_feature_extractor(net, enable_multi_task):
    """获取特征提取器，用于提取分类头之前的特征"""
    def extract_features(data):
        net.eval()
        with torch.no_grad():
            keys = list(data.keys())
            branches = []

            for i in range(net.branches):
                cnnx = net.cnnblock[i](data[keys[i]].cuda())
                linear = net.linear[i](data[keys[i + net.branches]].cuda())
                tranx = net.tranblock[i](linear + net.potions[i](linear))

                sqrt_n = int(tranx.shape[1]**0.5)
                tranx = tranx.view(tranx.shape[0], sqrt_n, sqrt_n, -1).permute(0, 3, 1, 2)
                x = net.cnn_tran_fuse[i](cnnx, tranx)
                branches.append(net.linear2[i](x))

            for i in range(net.branches):
                alph = net.region_alphes[i](branches[i])
                if i == 0:
                    alphes = alph
                else:
                    alphes = torch.cat((alphes, alph), dim=1)

            alphes_nor = torch.nn.functional.softmax(alphes, dim=1)
            Fm = branches[0] * alphes_nor[:, 0:1]
            for i in range(1, net.branches):
                Fm = Fm + branches[i] * alphes_nor[:, i:i+1]

            for i in range(net.branches):
                branches[i] = torch.cat((branches[i], Fm), dim=1)
                beta = net.region_beta[i](branches[i])
                if i == 0:
                    betas = beta
                else:
                    betas = torch.cat((betas, beta), dim=1)

            beta_nor = torch.nn.functional.softmax(betas, dim=1)
            Fm_final = branches[0] * beta_nor[:, 0:1]
            for i in range(1, net.branches):
                Fm_final = Fm_final + branches[i] * beta_nor[:, i:i+1]

            return Fm_final.cpu().numpy()
    
    return extract_features


def extract_features_for_best_models(base_dir):
    """遍历所有Pro_log_cross_subject_*文件夹，提取特征并保存"""
    from main_train_cross_subject_8label import Model2_8label
    
    method_folders = glob(os.path.join(base_dir, "Pro_log_cross_subject*"))
    
    for folder in method_folders:
        folder_name = os.path.basename(folder)
        print(f"\n{'='*60}")
        print(f"Processing: {folder_name}")
        print('='*60)
        
        log_file = os.path.join(folder, "log.txt")
        if not os.path.exists(log_file):
            log_file = os.path.join(folder, "log_fixed_SigleTask.txt")
        if not os.path.exists(log_file):
            log_file = os.path.join(folder, "log_cosine_SigleTask.txt")
        if not os.path.exists(log_file):
            print(f"Log file not found in {folder}")
            continue
        
        best_epoch = extract_best_epoch_from_log(log_file)
        print(f"Best epoch: {best_epoch}")
        
        enable_multi_task, loss_method, num_classes, is_coupled = extract_model_info_from_folder(folder_name)
        print(f"Multi-task: {enable_multi_task}, Loss method: {loss_method}, Coupled: {is_coupled}, Num classes: {num_classes}")
        
        model_files = glob(os.path.join(folder, "best_model_*.pth"))
        if not model_files:
            print(f"No model files found in {folder}")
            continue
        
        features_dir = os.path.join(folder, "features")
        if not os.path.exists(features_dir):
            os.makedirs(features_dir)
        
        print("Extracting features from all test subjects...")
        
        for modelFile in tqdm(model_files):
            match = re.search(r'test\[(\d+)\]', modelFile)
            if not match:
                continue
            
            test_subject = int(match.group(1))
            train_subjects = [i for i in range(1, 16) if i != test_subject]
            
            feature_file = os.path.join(features_dir, f"features_test_subject_{test_subject}.npy")
            
            if os.path.exists(feature_file):
                print(f"Feature file already exists for test subject {test_subject}, skipping...")
                continue
            
            try:
                tes_loader = getloader_cross_subject(
                    data_dir, train_subjects, [test_subject], 1,
                    batch_size=256, is_train=False, is_shuffle=False, num_workers=0
                )
            except Exception as e:
                print(f"Error loading data for test subject {test_subject}: {e}")
                continue
            
            if is_coupled:
                net = Model2_8label(num_coupled_class=num_classes).to(device)
            else:
                net = Model2(enable_multi_task=enable_multi_task, num_class=num_classes).to(device)
            
            try:
                checkpoint = torch.load(modelFile, map_location=device)
                net.load_state_dict(checkpoint, strict=False)
            except Exception as e:
                print(f"Error loading model {modelFile}: {e}")
                continue
            
            extract_fn = get_feature_extractor(net, enable_multi_task)
            
            net.eval()
            all_features = []
            all_labels = []
            
            with torch.no_grad():
                for step, data in enumerate(tes_loader):
                    images, labels, gender_labels = data
                    features = extract_fn(images)
                    all_features.append(features)
                    all_labels.extend(labels.numpy().tolist())
            
            if all_features:
                all_features = np.concatenate(all_features, axis=0)
                all_labels = np.array(all_labels)
                
                np.save(feature_file, all_features)
                print(f"Saved features for test subject {test_subject}: shape {all_features.shape}")


def main():
    import sys
    
    log_file = open("feature_extraction.log", "w", encoding="utf-8")
    
    class Logger:
        def __init__(self, file):
            self.file = file
        def write(self, text):
            self.file.write(text)
            self.file.flush()
        def flush(self):
            self.file.flush()
    
    sys.stdout = Logger(log_file)
    sys.stderr = Logger(log_file)
    
    base_dir = "."
    
    print("Starting feature extraction...")
    print(f"Data directory: {data_dir}")
    
    extract_features_for_best_models(base_dir)
    
    print("\nFeature extraction completed!")
    
    log_file.close()


if __name__ == "__main__":
    main()
