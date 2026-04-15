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
    task_type = 'MultiTask_8label' if enable_multi_task else 'SingleTask_8label'
    pro_log_dir_path = os.path.join(parent_dir, f'Pro_log_cross_subject_{task_type}_{loss_method}')
    
    if not os.path.exists(pro_log_dir_path):
        os.makedirs(pro_log_dir_path)
        print(f"Directory '{pro_log_dir_path}' created.")
    
    return pro_log_dir_path

class CoupledLabelLoss(nn.Module):
    """
    标签耦合损失函数
    将情绪四分类和性别二分类耦合成八分类，然后解耦计算各任务损失
    """
    def __init__(self, method='simple', alpha1=1.0, alpha2=1.0, gamma=2.0, model=None):
        super(CoupledLabelLoss, self).__init__()
        self.method = method
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.gamma = gamma
        self._model = model
        
        self.prior_loss_emotion = np.log(4)
        self.prior_loss_sex = np.log(2)
        
        self.register_buffer('init_loss_emotion', torch.tensor(1.0))
        self.register_buffer('init_loss_sex', torch.tensor(1.0))
        self.initialized = False
    
    def decouple_logits(self, coupled_logits):
        """
        解耦8分类logits得到情绪和性别的概率分布
        coupled_logits: [batch_size, 8] 8分类的logits
        返回:
            emotion_logits: [batch_size, 4] 情绪分类的logits
            gender_logits: [batch_size, 2] 性别分类的logits
        """
        coupled_probs = F.softmax(coupled_logits, dim=1)
        coupled_probs_matrix = coupled_probs.view(-1, 4, 2)
        
        emotion_probs = coupled_probs_matrix.sum(dim=2)
        gender_probs = coupled_probs_matrix.sum(dim=1)
        
        emotion_logits = torch.log(emotion_probs + 1e-8)
        gender_logits = torch.log(gender_probs + 1e-8)
        
        return emotion_logits, gender_logits
    
    def forward(self, coupled_logits, emotion_labels, gender_labels, model=None):
        """
        计算耦合标签的总损失
        """
        emotion_logits, gender_logits = self.decouple_logits(coupled_logits)
        
        loss_emotion = F.cross_entropy(emotion_logits, emotion_labels)
        loss_sex = F.cross_entropy(gender_logits, gender_labels)
        
        if not self.initialized and self.method == 'init':
            self.init_loss_emotion.copy_(loss_emotion.detach())
            self.init_loss_sex.copy_(loss_sex.detach())
            self.initialized = True
        
        if self.method == 'simple':
            total_loss = self.alpha1 * loss_emotion + self.alpha2 * loss_sex
        elif self.method == 'init':
            total_loss = (loss_emotion / (self.init_loss_emotion + 1e-8) + 
                         loss_sex / (self.init_loss_sex + 1e-8))
        elif self.method == 'prior':
            total_loss = (loss_emotion / self.prior_loss_emotion + 
                         loss_sex / self.prior_loss_sex)
        elif self.method == 'dynamic':
            total_loss = (loss_emotion / (loss_emotion.detach() + 1e-8) + 
                         loss_sex / (loss_sex.detach() + 1e-8))
        elif self.method == 'generalized':
            total_loss = (loss_emotion ** self.gamma + 
                         loss_sex ** self.gamma) ** (1/self.gamma)
        elif self.method == 'grad_normalized':
            total_loss = self.grad_normalized_loss(loss_emotion, loss_sex)
        else:
            raise ValueError(f"未知的损失方法: {self.method}")
        
        return total_loss, loss_emotion, loss_sex
    
    def grad_normalized_loss(self, loss_emotion, loss_sex):
        """梯度归一化损失"""
        if self._model is None:
            raise ValueError("使用 grad_normalized 方法需要传入 model 参数")
        
        with torch.no_grad():
            grads_emotion = torch.autograd.grad(loss_emotion, self._model.parameters(), 
                                               create_graph=False, retain_graph=True, allow_unused=True)
            grads_sex = torch.autograd.grad(loss_sex, self._model.parameters(), 
                                           create_graph=False, retain_graph=True, allow_unused=True)
            
            grad_norm1 = torch.sqrt(sum(g.norm()**2 for g in grads_emotion if g is not None))
            grad_norm2 = torch.sqrt(sum(g.norm()**2 for g in grads_sex if g is not None))
        
        grad_norm1 = torch.clamp(grad_norm1, min=1e-8)
        grad_norm2 = torch.clamp(grad_norm2, min=1e-8)
        
        return loss_emotion / grad_norm1 + loss_sex / grad_norm2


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


class Model2_8label(nn.Module):
    """
    8分类标签耦合模型
    使用统一分类头输出8个类别的概率
    """
    def __init__(self, in_channels=5, num_coupled_class=8):
        super(Model2_8label, self).__init__()
        self.branches = 7
        self.out_channels = 45
        self.dim = 45
        self.num_heads = 5
        self.fuse_dim = 90

        self.cnnblock = torch.nn.ModuleList([CNN.cnnBlcok(in_channels=in_channels, out_channels=self.out_channels, is_change_scale=True) for _ in range(self.branches)])
        self.linear = torch.nn.ModuleList([nn.Linear(in_channels, self.dim) for _ in range(self.branches + 1)])
        self.tranblock = torch.nn.ModuleList([Transformer_encoder(dim=self.dim, num_heads=self.num_heads,tran_num=3) for _ in range(self.branches)])
        self.cnn_tran_fuse = torch.nn.ModuleList([cnn_tran_fuse(in_channels=self.out_channels) for _ in range(self.branches)])

        from positional_encodings.torch_encodings import PositionalEncoding1D
        self.potions = torch.nn.ModuleList([PositionalEncoding1D(self.dim),
                                           PositionalEncoding1D(self.dim),
                                           PositionalEncoding1D(self.dim),
                                           PositionalEncoding1D(self.dim),
                                           PositionalEncoding1D(self.dim),
                                           PositionalEncoding1D(self.dim),
                                           PositionalEncoding1D(self.dim),
            ])
        self.linear2 = torch.nn.ModuleList([ 
            nn.Sequential(nn.Linear((self.out_channels*9), self.fuse_dim),nn.BatchNorm1d(self.fuse_dim)),
            nn.Sequential(nn.Linear((self.out_channels*9), self.fuse_dim),nn.BatchNorm1d(self.fuse_dim)),
            nn.Sequential(nn.Linear((self.out_channels*9), self.fuse_dim),nn.BatchNorm1d(self.fuse_dim)),
            nn.Sequential(nn.Linear((self.out_channels*9), self.fuse_dim),nn.BatchNorm1d(self.fuse_dim)),
            nn.Sequential(nn.Linear((self.out_channels*9), self.fuse_dim),nn.BatchNorm1d(self.fuse_dim)),
            nn.Sequential(nn.Linear((self.out_channels*25), self.fuse_dim),nn.BatchNorm1d(self.fuse_dim)),
            nn.Sequential(nn.Linear((self.out_channels*9), self.fuse_dim),nn.BatchNorm1d(self.fuse_dim)),]
        )

        self.region_alphes = torch.nn.ModuleList([
                            region_att(self.fuse_dim),
                            region_att(self.fuse_dim),
                            region_att(self.fuse_dim),
                            region_att(self.fuse_dim),
                            region_att(self.fuse_dim),
                            region_att(self.fuse_dim),
                            region_att(self.fuse_dim),
            ])
        self.region_beta = torch.nn.ModuleList([
                            region_att(self.fuse_dim+self.fuse_dim),
                            region_att(self.fuse_dim+self.fuse_dim),
                            region_att(self.fuse_dim+self.fuse_dim),
                            region_att(self.fuse_dim+self.fuse_dim),
                            region_att(self.fuse_dim+self.fuse_dim),
                            region_att(self.fuse_dim+self.fuse_dim),
                            region_att(self.fuse_dim+self.fuse_dim),
            ])

        self.fc = nn.Linear(self.fuse_dim*2, num_coupled_class)

    def forward(self, data):
        keys = list(data.keys())
        
        branches = []

        for i in range(self.branches):
            cnnx = self.cnnblock[i](data[keys[i]].cuda())
            linear = self.linear[i](data[keys[i + self.branches]].cuda())
            tranx= self.tranblock[i](linear + self.potions[i](linear))

            sqrt_n = int(tranx.shape[1]**0.5)
            tranx = tranx.view(tranx.shape[0], sqrt_n, sqrt_n, -1).permute(0, 3, 1, 2)
            x = self.cnn_tran_fuse[i](cnnx, tranx)
            branches.append(self.linear2[i](x)) 

        for i in range(self.branches):
            alph = self.region_alphes[i](branches[i])
            if i==0:
                alphes = alph
            else:
                alphes = torch.cat((alphes,alph), dim=1)

        alphes_nor = F.softmax(alphes, dim=1)
        Fm = branches[0] * alphes_nor[:,0:1] + branches[1] * alphes_nor[:,1:2] + branches[2] * alphes_nor[:,2:3] + branches[3] * alphes_nor[:,3:4] + branches[4] * alphes_nor[:,4:5] + branches[5] * alphes_nor[:,5:6] + branches[6] * alphes_nor[:,6:7] 
        
        for i in range(self.branches):
            branches[i] = torch.cat((branches[i], Fm), dim=1)
            beta = self.region_beta[i](branches[i])
            if i==0:
                betas = beta
            else:
                betas = torch.cat((betas,beta), dim=1)

        beta_nor = F.softmax(betas, dim=1)
        Fm = branches[0] * beta_nor[:,0:1] + branches[1] * beta_nor[:,1:2] + branches[2] * beta_nor[:,2:3] + branches[3] * beta_nor[:,3:4] + branches[4] * beta_nor[:,4:5] + branches[5] * beta_nor[:,5:6] + branches[6] * beta_nor[:,6:7] 

        coupled_logits = self.fc(Fm)
        
        return coupled_logits, alphes


data_dir = "./datasets/SEED-IV/eeg_feature_smooth/"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(device)

ENABLE_MULTI_TASK = True
LOSS_METHOD = 'grad_normalized'
LOSS_ALPHA1 = 1.0
LOSS_ALPHA2 = 1.0
LOSS_GAMMA = 2.0

exp_dir = cre_prolog(enable_multi_task=ENABLE_MULTI_TASK, loss_method=LOSS_METHOD)
log_file = f"{exp_dir}/log.txt"


def train_cross_subject_8label(train_subjects, test_subjects, session_num=1, batch_size=32, lr=0.001, 
                    epochs=240, use_lr_scheduler=True, T_max=40, drop_rate=0, num_workers=0,
                    enable_multi_task=True, loss_method='simple', loss_alpha1=1.0, loss_alpha2=1.0, loss_gamma=2.0):
    
    tra_loader = getloader_cross_subject(data_dir, train_subjects, test_subjects, session_num, 
                                   batch_size=batch_size, is_train=True, is_shuffle=True, num_workers=num_workers)
    tes_loader = getloader_cross_subject(data_dir, train_subjects, test_subjects, session_num,
                                   batch_size=batch_size, is_train=False, is_shuffle=True, num_workers=num_workers)
    
    net = Model2_8label().to(device)
    
    loss_function2 = region_loss(beta=0.1)
    
    if enable_multi_task:
        coupled_loss = CoupledLabelLoss(method=loss_method, alpha1=loss_alpha1, 
                                       alpha2=loss_alpha2, gamma=loss_gamma, model=net)
    else:
        loss_function = nn.CrossEntropyLoss()
    
    optimizer = optim.Adam(net.parameters(), lr=lr)
    
    if use_lr_scheduler:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max)
    
    best_acc = 0
    best_epoch = 0
    best_sex_acc = 0
    
    for epoch in tqdm(range(epochs)):
        tra_loss = 0
        tes_loss = 0
        tra_acc = 0
        tes_acc = 0
        tra_sex_loss = 0
        tes_sex_loss = 0
        tra_sex_acc = 0
        tes_sex_acc = 0
        tra_emotion_loss = 0
        tes_emotion_loss = 0
        
        net.train()
        for step, data in enumerate(tra_loader):
            images, labels, gender_labels = data
            coupled_labels = labels * 2 + gender_labels
            
            coupled_logits, alphes = net(images)

            optimizer.zero_grad()
            
            if enable_multi_task:
                loss, loss_emotion, loss_sex = coupled_loss(coupled_logits, labels.to(device), 
                                                           gender_labels.to(device))
                loss = loss + loss_function2(alphes) + parameter_Regular(net, lambada=0.01)
            else:
                loss = loss_function(coupled_logits, coupled_labels.to(device)) + loss_function2(alphes) + parameter_Regular(net, lambada=0.01)
            
            loss.backward()
            optimizer.step()
            
            emotion_logits, gender_logits = coupled_loss.decouple_logits(coupled_logits)
            predict_y = torch.max(emotion_logits, dim=1)[1]
            tra_acc += (predict_y == labels.to(device)).sum().item()
            tra_loss += loss.item()
            
            if enable_multi_task:
                predict_y_sex = torch.max(gender_logits, dim=1)[1]
                tra_sex_acc += (predict_y_sex == gender_labels.to(device)).sum().item()
                tra_sex_loss += loss_sex.item()
                tra_emotion_loss += loss_emotion.item()
        
        tra_loss = tra_loss / len(tra_loader)
        tra_acc = tra_acc / len(tra_loader.dataset)
        if enable_multi_task:
            tra_sex_loss = tra_sex_loss / len(tra_loader)
            tra_sex_acc = tra_sex_acc / len(tra_loader.dataset)
            tra_emotion_loss = tra_emotion_loss / len(tra_loader)

        net.eval()
        with torch.no_grad():
            for step, data in enumerate(tes_loader):
                images, labels, gender_labels = data
                coupled_labels = labels * 2 + gender_labels
                
                coupled_logits, alphes = net(images)
                
                if enable_multi_task:
                    loss, loss_emotion, loss_sex = coupled_loss(coupled_logits, labels.to(device), 
                                                               gender_labels.to(device))
                    loss = loss + loss_function2(alphes) + parameter_Regular(net, lambada=0.01)
                else:
                    loss = loss_function(coupled_logits, coupled_labels.to(device)) + loss_function2(alphes) + parameter_Regular(net, lambada=0.01)

                emotion_logits, gender_logits = coupled_loss.decouple_logits(coupled_logits)
                predict_y = torch.max(emotion_logits, dim=1)[1]
                tes_acc += (predict_y == labels.to(device)).sum().item()
                tes_loss += loss.item()
                
                if enable_multi_task:
                    predict_y_sex = torch.max(gender_logits, dim=1)[1]
                    tes_sex_acc += (predict_y_sex == gender_labels.to(device)).sum().item()
                    tes_sex_loss += loss_sex.item()
                    tes_emotion_loss += loss_emotion.item()

            tes_loss = tes_loss / len(tes_loader)
            tes_acc = tes_acc / len(tes_loader.dataset)
            if enable_multi_task:
                tes_sex_loss = tes_sex_loss / len(tes_loader)
                tes_sex_acc = tes_sex_acc / len(tes_loader.dataset)
                tes_emotion_loss = tes_emotion_loss / len(tes_loader)
            
            if tes_acc > best_acc:
                best_acc = tes_acc
                best_epoch = epoch + 1
                best_sex_acc = tes_sex_acc
                torch.save(net.state_dict(), f"{exp_dir}/best_model_train{train_subjects}_test{test_subjects}_session{session_num}.pth")

        if enable_multi_task:
            print(f'\n Epoch {epoch} tra_loss: {tra_loss:.4f}, tra_acc: {tra_acc:.4f}, tra_emotion_loss: {tra_emotion_loss:.4f}, tra_sex_loss: {tra_sex_loss:.4f}, tra_sex_acc: {tra_sex_acc:.4f}, tes_acc: {tes_acc:.4f}, tes_loss: {tes_loss:.4f}, tes_emotion_loss: {tes_emotion_loss:.4f}, tes_sex_loss: {tes_sex_loss:.4f}, tes_sex_acc: {tes_sex_acc:.4f}, best_acc: {best_acc:.4f}, best_epoch: {best_epoch} ')
            with open(log_file, 'a') as file:
                line_to_write = f'Epoch {epoch} tra_loss: {tra_loss:.4f}, tra_acc: {tra_acc:.4f}, tra_emotion_loss: {tra_emotion_loss:.4f}, tra_sex_loss: {tra_sex_loss:.4f}, tra_sex_acc: {tra_sex_acc:.4f}, tes_acc: {tes_acc:.4f}, tes_loss: {tes_loss:.4f}, tes_emotion_loss: {tes_emotion_loss:.4f}, tes_sex_loss: {tes_sex_loss:.4f}, tes_sex_acc: {tes_sex_acc:.4f}, best_acc: {best_acc:.4f}, best_epoch: {best_epoch}\n'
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

    return best_acc, best_epoch, best_sex_acc


if __name__ == '__main__':
    
    batch_size = Config.BATCH_SIZE
    lr = Config.LEARNING_RATE
    epoch = Config.EPOCHS
    use_lr_scheduler = Config.USE_LR_SCHEDULER
    T_max = Config.T_MAX
    drop_rate = Config.DROP_RATE
    num_workers = Config.NUM_WORKERS
    
    EXPERIMENT_TYPE = Config.CROSS_SUBJECT_TYPE
    
    lr_scheduler_info = f"CosineAnnealingLR (T_max={T_max})" if use_lr_scheduler else "Fixed LR"
    print(f"\n==================== Training Configuration (8-Label Coupled) ====================")
    print(f"Multi-Task Learning (Coupled): {ENABLE_MULTI_TASK}")
    print(f"Loss Method: {LOSS_METHOD}")
    if ENABLE_MULTI_TASK:
        print(f"Loss Alpha1 (Emotion): {LOSS_ALPHA1}, Alpha2 (Gender): {LOSS_ALPHA2}")
        print(f"Loss Gamma: {LOSS_GAMMA}")
    print(f"Learning Rate Scheduler: {lr_scheduler_info}")
    print(f"Batch Size: {batch_size}, Learning Rate: {lr}, Epochs: {epoch}, Num Workers: {num_workers}")
    print(f"Experiment Type: {EXPERIMENT_TYPE}")
    
    with open(log_file, 'a') as file:
        file.write(f"\n==================== Training Configuration (8-Label Coupled) ====================\n")
        file.write(f"Multi-Task Learning (Coupled): {ENABLE_MULTI_TASK}\n")
        file.write(f"Loss Method: {LOSS_METHOD}\n")
        if ENABLE_MULTI_TASK:
            file.write(f"Loss Alpha1 (Emotion): {LOSS_ALPHA1}, Alpha2 (Gender): {LOSS_ALPHA2}\n")
            file.write(f"Loss Gamma: {LOSS_GAMMA}\n")
        file.write(f"Learning Rate Scheduler: {lr_scheduler_info}\n")
        file.write(f"Batch Size: {batch_size}, Learning Rate: {lr}, Epochs: {epoch}, Num Workers: {num_workers}\n")
        file.write(f"Experiment Type: {EXPERIMENT_TYPE}\n")
    
    if EXPERIMENT_TYPE == 'loso':
        all_subjects = list(range(1, 16))
        test_results = []
        
        for test_subject in all_subjects:
            train_subjects = [s for s in all_subjects if s != test_subject]
            print(f'\n==================== Training on subjects {train_subjects}, Testing on subject {test_subject} ====================')
            with open(log_file, 'a') as file:
                file.write(f'\n==================== Training on subjects {train_subjects}, Testing on subject {test_subject} ====================\n')
            
            best_acc, best_epoch, best_sex_acc = train_cross_subject_8label(train_subjects, [test_subject], session_num=1, 
                                                     batch_size=batch_size, lr=lr, epochs=epoch, 
                                                     use_lr_scheduler=use_lr_scheduler, T_max=T_max, drop_rate=drop_rate,
                                                     num_workers=num_workers,
                                                     enable_multi_task=ENABLE_MULTI_TASK, 
                                                     loss_method=LOSS_METHOD,
                                                     loss_alpha1=LOSS_ALPHA1, loss_alpha2=LOSS_ALPHA2, 
                                                     loss_gamma=LOSS_GAMMA)
            test_results.append({'test_subject': test_subject, 'accuracy': best_acc, 'best_epoch': best_epoch, 'sex_accuracy': best_sex_acc})
    
    elif EXPERIMENT_TYPE == 'split':
        train_subjects = Config.CROSS_SUBJECT_TRAIN_SUBJECTS
        test_subjects = Config.CROSS_SUBJECT_TEST_SUBJECTS
        
        print(f'\n==================== Training on subjects {train_subjects}, Testing on subjects {test_subjects} ====================')
        with open(log_file, 'a') as file:
            file.write(f'\n==================== Training on subjects {train_subjects}, Testing on subjects {test_subjects} ====================\n')
        
        best_acc, best_epoch, best_sex_acc = train_cross_subject_8label(train_subjects, test_subjects, session_num=1,
                                               batch_size=batch_size, lr=lr, epochs=epoch,
                                               use_lr_scheduler=use_lr_scheduler, T_max=T_max, drop_rate=drop_rate,
                                               num_workers=num_workers,
                                               enable_multi_task=ENABLE_MULTI_TASK,
                                               loss_method=LOSS_METHOD,
                                               loss_alpha1=LOSS_ALPHA1, loss_alpha2=LOSS_ALPHA2,
                                               loss_gamma=LOSS_GAMMA)
        test_results = [{'test_subjects': test_subjects, 'accuracy': best_acc, 'best_epoch': best_epoch, 'sex_accuracy': best_sex_acc}]
    
    if EXPERIMENT_TYPE == 'loso':
        print('\n==================== Cross-Subject Results Summary (8-Label Coupled) ====================')
        with open(log_file, 'a') as file:
            file.write('\n==================== Cross-Subject Results Summary (8-Label Coupled) ====================\n')
        
        for result in test_results:
            print(f"Subject {result['test_subject']}: Emotion Acc = {result['accuracy']:.4f}, Gender Acc = {result['sex_accuracy']:.4f}, Best Epoch = {result['best_epoch']}")
            with open(log_file, 'a') as file:
                file.write(f"Subject {result['test_subject']}: Emotion Acc = {result['accuracy']:.4f}, Gender Acc = {result['sex_accuracy']:.4f}, Best Epoch = {result['best_epoch']}\n")
        
        accuracies = [r['accuracy'] for r in test_results]
        sex_accuracies = [r['sex_accuracy'] for r in test_results]
        mean_acc = np.mean(accuracies)
        std_acc = np.std(accuracies, ddof=1)
        mean_sex_acc = np.mean(sex_accuracies)
        std_sex_acc = np.std(sex_accuracies, ddof=1)
        
        print(f"\nMean Emotion Accuracy: {mean_acc:.4f} ± {std_acc:.4f}")
        print(f"Mean Gender Accuracy: {mean_sex_acc:.4f} ± {std_sex_acc:.4f}")
        with open(log_file, 'a') as file:
            file.write(f"\nMean Emotion Accuracy: {mean_acc:.4f} ± {std_acc:.4f}\n")
            file.write(f"Mean Gender Accuracy: {mean_sex_acc:.4f} ± {std_sex_acc:.4f}\n")
    
    elif EXPERIMENT_TYPE == 'split':
        print('\n==================== Cross-Subject Results Summary (8-Label Coupled) ====================')
        with open(log_file, 'a') as file:
            file.write('\n==================== Cross-Subject Results Summary (8-Label Coupled) ====================\n')
        
        print(f"Training on subjects {train_subjects}, Testing on subjects {test_subjects}")
        print(f"Emotion Accuracy: {test_results[0]['accuracy']:.4f}, Gender Accuracy: {test_results[0]['sex_accuracy']:.4f}, Best Epoch: {test_results[0]['best_epoch']}")
        with open(log_file, 'a') as file:
            file.write(f"Training on subjects {train_subjects}, Testing on subjects {test_subjects}\n")
            file.write(f"Emotion Accuracy: {test_results[0]['accuracy']:.4f}, Gender Accuracy: {test_results[0]['sex_accuracy']:.4f}, Best Epoch: {test_results[0]['best_epoch']}\n")
