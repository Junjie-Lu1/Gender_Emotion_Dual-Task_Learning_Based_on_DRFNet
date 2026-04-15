import torch
import torch.nn as nn
import numpy as np
import torch.optim as optim
from torch.nn import functional as F
import os, random
from tqdm import *

from model import *
import CNN
from Loss_function import MultiTaskLoss
from config import Config
from data_input_cross_subject import getloader_cross_subject

def seed_torch(seed=12):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
seed_torch()

def parameter_Regular(model, lambada=0.0005):
    reg_loss = 0.0
    for param in model.parameters():
        reg_loss += torch.norm(param, p=2)
    return reg_loss * lambada

def cre_prolog(enable_multi_task=False, loss_method='simple'):
    current_script_path = os.path.abspath(__file__)
    parent_dir = os.path.dirname(current_script_path)
    task_type = 'MultiTask' if enable_multi_task else 'SingleTask'
    pro_log_dir_path = os.path.join(parent_dir, f'Pro_log_cross_subject_{task_type}_{loss_method}')
    
    if not os.path.exists(pro_log_dir_path):
        os.makedirs(pro_log_dir_path)
        print(f"Directory '{pro_log_dir_path}' created.")
    
    return pro_log_dir_path


data_dir = "./datasets/SEED-IV/eeg_feature_smooth/"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)

ENABLE_MULTI_TASK = Config.ENABLE_MULTI_TASK
LOSS_METHOD = Config.LOSS_METHOD

exp_dir = cre_prolog(enable_multi_task=ENABLE_MULTI_TASK, loss_method=LOSS_METHOD)
log_file = f"{exp_dir}/log.txt"


class LSR(nn.Module):
    def __init__(self, n_classes=7, eps=0.1):
        super(LSR, self).__init__()
        self.n_classes = n_classes
        self.eps = eps

    def forward(self, outputs, labels):
        assert outputs.size(0) == labels.size(0)
        n_classes = self.n_classes
        one_hot = F.one_hot(labels, n_classes).float()
        mask = ~(one_hot > 0)
        smooth_labels = torch.masked_fill(one_hot, mask, self.eps / (n_classes - 1))
        smooth_labels = torch.masked_fill(smooth_labels, ~mask, 1 - self.eps)
        ce_loss = torch.sum(-smooth_labels * F.log_softmax(outputs, 1), dim=1).mean()
        return ce_loss


class region_loss(nn.Module):
    def __init__(self, beta=0.1):
        super(region_loss, self).__init__()
        self.beta = beta

    def forward(self, alpha):
        loss_wt = 0.0
        size = alpha.shape[0]
        for i in range(size):
            loss_wt += self.total_loss(alpha[i])
        return loss_wt/size

    def total_loss(self, alpha, lambda_sim=1.0, lambda_reg=1.0, lambda_imp=1.0, lambda_max_alpha=1.0):
        reg_loss = self.alpha_regularization_loss(alpha)
        imp_loss = self.importance_loss(alpha)
        max_alpha_loss = self.max_alpha_loss(alpha)
        
        total = lambda_reg * reg_loss + lambda_imp * imp_loss + lambda_max_alpha * max_alpha_loss
        return total

    def alpha_regularization_loss(self, alpha):
        alpha_mean = alpha.mean(dim=-1, keepdim=True)
        loss = torch.sum((alpha - alpha_mean) ** 2)
        return loss.unsqueeze(0)

    def importance_loss(self, alpha):
        return -torch.sum(alpha * torch.log(alpha + 1e-8)).unsqueeze(0)

    def max_alpha_loss(self, alpha):
        alphas_part_max = torch.max(alpha, dim=0)[0]
        return max(torch.Tensor([0]).cuda(), (self.beta - alphas_part_max).unsqueeze(0))


def train_cross_subject(train_subjects, test_subjects, session_num=1, batch_size=32, lr=0.001, 
                    epochs=240, use_lr_scheduler=True, T_max=40, drop_rate=0, num_workers=0,
                    enable_multi_task=False, loss_method='simple', loss_alpha1=1.0, loss_alpha2=1.0, loss_gamma=2.0):
    
    tra_loader = getloader_cross_subject(data_dir, train_subjects, test_subjects, session_num, 
                                   batch_size=batch_size, is_train=True, is_shuffle=True, num_workers=num_workers)
    tes_loader = getloader_cross_subject(data_dir, train_subjects, test_subjects, session_num,
                                   batch_size=batch_size, is_train=False, is_shuffle=True, num_workers=num_workers)
    
    net = Model2(enable_multi_task=enable_multi_task).to(device)
    
    loss_function = nn.CrossEntropyLoss()
    loss_function2 = region_loss(beta=0.1)
    
    if enable_multi_task:
        loss_function_sex = nn.CrossEntropyLoss()
        multi_task_loss = MultiTaskLoss(config=Config, method=loss_method, alpha1=loss_alpha1, 
                                     alpha2=loss_alpha2, gamma=loss_gamma, model=net)
    
    optimizer = optim.Adam(net.parameters(), lr=lr)
    
    if use_lr_scheduler:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max)
    
    best_acc = 0
    best_epoch = 0
    
    for epoch in tqdm(range(epochs)):
        tra_loss = 0
        tes_loss = 0
        tra_acc = 0
        tes_acc = 0
        tra_sex_loss = 0
        tes_sex_loss = 0
        tra_sex_acc = 0
        tes_sex_acc = 0
        net.train()
        for step, data in enumerate(tra_loader):
            images, labels, gender_labels = data
            if enable_multi_task:
                outputs, outputs_sex, alphes = net(images)
            else:
                outputs, alphes = net(images)

            optimizer.zero_grad()
            
            if enable_multi_task:
                loss_emotion = loss_function(outputs, labels.to(device))
                loss_sex = loss_function_sex(outputs_sex, gender_labels.to(device))
                loss = multi_task_loss(loss_emotion, loss_sex) + loss_function2(alphes) + parameter_Regular(net, lambada=0.01)
            else:
                loss = loss_function(outputs, labels.to(device)) + loss_function2(alphes) + parameter_Regular(net, lambada=0.01)
            loss.backward()
            optimizer.step()
            
            predict_y = torch.max(outputs, dim=1)[1]
            tra_acc += (predict_y == labels.to(device)).sum().item()
            tra_loss += loss.item()
            
            if enable_multi_task:
                predict_y_sex = torch.max(outputs_sex, dim=1)[1]
                tra_sex_acc += (predict_y_sex == gender_labels.to(device)).sum().item()
                tra_sex_loss += loss_sex.item()
        
        tra_loss = tra_loss / len(tra_loader)
        tra_acc = tra_acc / len(tra_loader.dataset)
        if enable_multi_task:
            tra_sex_loss = tra_sex_loss / len(tra_loader)
            tra_sex_acc = tra_sex_acc / len(tra_loader.dataset)

        net.eval()
        with torch.no_grad():
            for step, data in enumerate(tes_loader):
                images, labels, gender_labels = data
                if enable_multi_task:
                    outputs, outputs_sex, alphes = net(images)
                else:
                    outputs, alphes = net(images)
                
                if enable_multi_task:
                    loss_emotion = loss_function(outputs, labels.to(device))
                    loss_sex = loss_function_sex(outputs_sex, gender_labels.to(device))
                    loss = multi_task_loss(loss_emotion, loss_sex) + loss_function2(alphes) + parameter_Regular(net, lambada=0.01)
                else:
                    loss = loss_function(outputs, labels.to(device)) + loss_function2(alphes) + parameter_Regular(net, lambada=0.01)

                predict_y = torch.max(outputs, dim=1)[1]
                tes_acc += (predict_y == labels.to(device)).sum().item()
                tes_loss += loss.item()
                
                if enable_multi_task:
                    predict_y_sex = torch.max(outputs_sex, dim=1)[1]
                    tes_sex_acc += (predict_y_sex == gender_labels.to(device)).sum().item()
                    tes_sex_loss += loss_sex.item()

            tes_loss = tes_loss / len(tes_loader)
            tes_acc = tes_acc / len(tes_loader.dataset)
            if enable_multi_task:
                tes_sex_loss = tes_sex_loss / len(tes_loader)
                tes_sex_acc = tes_sex_acc / len(tes_loader.dataset)
            
            if tes_acc > best_acc:
                best_acc = tes_acc
                best_epoch = epoch + 1
                torch.save(net.state_dict(), f"{exp_dir}/best_model_train{train_subjects}_test{test_subjects}_session{session_num}.pth")

        if enable_multi_task:
            print(f'\n Epoch {epoch} tra_loss: {tra_loss:.4f}, tra_acc: {tra_acc:.4f}, tra_sex_loss: {tra_sex_loss:.4f}, tra_sex_acc: {tra_sex_acc:.4f}, tes_acc: {tes_acc:.4f}, tes_loss: {tes_loss:.4f}, tes_sex_loss: {tes_sex_loss:.4f}, tes_sex_acc: {tes_sex_acc:.4f}, best_acc: {best_acc:.4f}, best_epoch: {best_epoch} ')
            with open(log_file, 'a') as file:
                line_to_write = f'Epoch {epoch} tra_loss: {tra_loss:.4f}, tra_acc: {tra_acc:.4f}, tra_sex_loss: {tra_sex_loss:.4f}, tra_sex_acc: {tra_sex_acc:.4f}, tes_acc: {tes_acc:.4f}, tes_loss: {tes_loss:.4f}, tes_sex_loss: {tes_sex_loss:.4f}, tes_sex_acc: {tes_sex_acc:.4f}, best_acc: {best_acc:.4f}, best_epoch: {best_epoch}\n'
                file.write(line_to_write)
        else:
            print(f'\n Epoch {epoch} tra_loss: {tra_loss:.4f}, tra_acc: {tra_acc:.4f}, tes_acc: {tes_acc:.4f}, tes_loss: {tes_loss:.4f}, best_acc: {best_acc:.4f}, best_epoch: {best_epoch} ')
            with open(log_file, 'a') as file:
                line_to_write = f'Epoch {epoch} tra_loss: {tra_loss:.4f}, tra_acc: {tra_acc:.4f}, tes_acc: {tes_acc:.4f}, tes_loss: {tes_loss:.4f}, best_acc: {best_acc:.4f}, best_epoch: {best_epoch}\n'
                file.write(line_to_write)
        if tes_acc > 0.9999:
            break
        
        if use_lr_scheduler:
            scheduler.step()

    return best_acc, best_epoch


if __name__ == '__main__':
    
    ENABLE_MULTI_TASK = Config.ENABLE_MULTI_TASK
    LOSS_METHOD = Config.LOSS_METHOD
    LOSS_ALPHA1 = Config.LOSS_ALPHA1
    LOSS_ALPHA2 = Config.LOSS_ALPHA2
    LOSS_GAMMA = Config.LOSS_GAMMA
    
    batch_size = Config.BATCH_SIZE
    lr = Config.LEARNING_RATE
    epoch = Config.EPOCHS
    use_lr_scheduler = False
    T_max = Config.T_MAX
    drop_rate = Config.DROP_RATE
    num_workers = Config.NUM_WORKERS
    
    # ==================== 跨被试实验设置 ====================
    EXPERIMENT_TYPE = Config.CROSS_SUBJECT_TYPE  # 'loso': Leave-One-Subject-Out, 'split': 固定划分
    
    lr_scheduler_info = f"CosineAnnealingLR (T_max={T_max})" if use_lr_scheduler else "Fixed LR"
    print(f"\n==================== Training Configuration ====================")
    print(f"Multi-Task Learning: {ENABLE_MULTI_TASK}")
    print(f"Loss Method: {LOSS_METHOD}")
    if ENABLE_MULTI_TASK:
        print(f"Loss Alpha1 (Emotion): {LOSS_ALPHA1}, Alpha2 (Gender): {LOSS_ALPHA2}")
        print(f"Loss Gamma: {LOSS_GAMMA}")
    print(f"Learning Rate Scheduler: {lr_scheduler_info}")
    print(f"Batch Size: {batch_size}, Learning Rate: {lr}, Epochs: {epoch}, Num Workers: {num_workers}")
    print(f"Experiment Type: {EXPERIMENT_TYPE}")
    
    with open(log_file, 'a') as file:
        file.write(f"\n==================== Training Configuration ====================\n")
        file.write(f"Multi-Task Learning: {ENABLE_MULTI_TASK}\n")
        file.write(f"Loss Method: {LOSS_METHOD}\n")
        if ENABLE_MULTI_TASK:
            file.write(f"Loss Alpha1 (Emotion): {LOSS_ALPHA1}, Alpha2 (Gender): {LOSS_ALPHA2}\n")
            file.write(f"Loss Gamma: {LOSS_GAMMA}\n")
        file.write(f"Learning Rate Scheduler: {lr_scheduler_info}\n")
        file.write(f"Batch Size: {batch_size}, Learning Rate: {lr}, Epochs: {epoch}, Num Workers: {num_workers}\n")
        file.write(f"Experiment Type: {EXPERIMENT_TYPE}\n")
    
    if EXPERIMENT_TYPE == 'loso':
        # Leave-One-Subject-Out: 每次用14个受试者训练，1个受试者测试
        all_subjects = list(range(1, 16))
        test_results = []
        
        for test_subject in all_subjects:
            train_subjects = [s for s in all_subjects if s != test_subject]
            print(f'\n==================== Training on subjects {train_subjects}, Testing on subject {test_subject} ====================')
            with open(log_file, 'a') as file:
                file.write(f'\n==================== Training on subjects {train_subjects}, Testing on subject {test_subject} ====================\n')
            
            best_acc, best_epoch = train_cross_subject(train_subjects, [test_subject], session_num=1, 
                                                     batch_size=batch_size, lr=lr, epochs=epoch, 
                                                     use_lr_scheduler=use_lr_scheduler, T_max=T_max, drop_rate=drop_rate,
                                                     num_workers=num_workers,
                                                     enable_multi_task=ENABLE_MULTI_TASK, 
                                                     loss_method=LOSS_METHOD,
                                                     loss_alpha1=LOSS_ALPHA1, loss_alpha2=LOSS_ALPHA2, 
                                                     loss_gamma=LOSS_GAMMA)
            test_results.append({'test_subject': test_subject, 'accuracy': best_acc, 'best_epoch': best_epoch})
    
    elif EXPERIMENT_TYPE == 'split':
        # 固定划分: 用前10个受试者训练，后5个受试者测试
        train_subjects = Config.CROSS_SUBJECT_TRAIN_SUBJECTS
        test_subjects = Config.CROSS_SUBJECT_TEST_SUBJECTS
        
        print(f'\n==================== Training on subjects {train_subjects}, Testing on subjects {test_subjects} ====================')
        with open(log_file, 'a') as file:
            file.write(f'\n==================== Training on subjects {train_subjects}, Testing on subjects {test_subjects} ====================\n')
        
        best_acc, best_epoch = train_cross_subject(train_subjects, test_subjects, session_num=1,
                                               batch_size=batch_size, lr=lr, epochs=epoch,
                                               use_lr_scheduler=use_lr_scheduler, T_max=T_max, drop_rate=drop_rate,
                                               num_workers=num_workers,
                                               enable_multi_task=ENABLE_MULTI_TASK,
                                               loss_method=LOSS_METHOD,
                                               loss_alpha1=LOSS_ALPHA1, loss_alpha2=LOSS_ALPHA2,
                                               loss_gamma=LOSS_GAMMA)
        test_results = [{'test_subjects': test_subjects, 'accuracy': best_acc, 'best_epoch': best_epoch}]
    
    # ==================== 结果汇总 ====================
    if EXPERIMENT_TYPE == 'loso':
        print('\n==================== Cross-Subject Results Summary ====================')
        with open(log_file, 'a') as file:
            file.write('\n==================== Cross-Subject Results Summary ====================\n')
        
        for result in test_results:
            print(f"Subject {result['test_subject']}: Accuracy = {result['accuracy']:.4f}, Best Epoch = {result['best_epoch']}")
            with open(log_file, 'a') as file:
                file.write(f"Subject {result['test_subject']}: Accuracy = {result['accuracy']:.4f}, Best Epoch = {result['best_epoch']}\n")
        
        accuracies = [r['accuracy'] for r in test_results]
        mean_acc = np.mean(accuracies)
        std_acc = np.std(accuracies, ddof=1)
        
        print(f"\nMean Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
        with open(log_file, 'a') as file:
            file.write(f"\nMean Accuracy: {mean_acc:.4f} ± {std_acc:.4f}\n")
    
    elif EXPERIMENT_TYPE == 'split':
        print('\n==================== Cross-Subject Results Summary ====================')
        with open(log_file, 'a') as file:
            file.write('\n==================== Cross-Subject Results Summary ====================\n')
        
        print(f"Training on subjects {train_subjects}, Testing on subjects {test_subjects}")
        print(f"Accuracy: {test_results[0]['accuracy']:.4f}, Best Epoch: {test_results[0]['best_epoch']}")
        with open(log_file, 'a') as file:
            file.write(f"Training on subjects {train_subjects}, Testing on subjects {test_subjects}\n")
            file.write(f"Accuracy: {test_results[0]['accuracy']:.4f}, Best Epoch: {test_results[0]['best_epoch']}\n")
