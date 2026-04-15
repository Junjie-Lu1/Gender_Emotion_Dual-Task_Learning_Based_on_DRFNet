"""
配置文件 - 超参数集中管理
"""

class Config:
    learning_rate = 0.001
    batch_size = 512
    epochs = 50
    dropout = 0.4
    weight_decay = 5e-4
    
    num_test_subjects = 3
    test_ratio = 0.2
    random_seed = 42
    
    test_subjects_manual = [2, 13, 14]
    
    transformer_d_model = 64
    transformer_nhead = 4
    transformer_num_layers = 2
    transformer_dim_feedforward = 128
    
    cascade_d_model = 64
    cascade_nhead = 4
    cascade_num_layers = 2
    cascade_dim_feedforward = 128
    
    fc_hidden_dim = 128
    fc_hidden_dim_large = 256
    
    unified_dim = 180
    
    log_to_file = True
    log_dir = 'logs'
    
    @classmethod
    def display(cls):
        print("=" * 50)
        print("当前配置参数:")
        print("=" * 50)
        print(f"learning_rate:          {cls.learning_rate}")
        print(f"batch_size:             {cls.batch_size}")
        print(f"epochs:                 {cls.epochs}")
        print(f"dropout:                {cls.dropout}")
        print(f"weight_decay:           {cls.weight_decay}")
        print(f"num_test_subjects:      {cls.num_test_subjects}")
        print(f"test_ratio:             {cls.test_ratio}")
        print(f"random_seed:            {cls.random_seed}")
        print(f"test_subjects_manual:   {cls.test_subjects_manual}")
        print(f"transformer_d_model:    {cls.transformer_d_model}")
        print(f"transformer_nhead:      {cls.transformer_nhead}")
        print(f"transformer_num_layers: {cls.transformer_num_layers}")
        print(f"transformer_dim_ff:     {cls.transformer_dim_feedforward}")
        print(f"cascade_d_model:        {cls.cascade_d_model}")
        print(f"cascade_nhead:          {cls.cascade_nhead}")
        print(f"cascade_num_layers:     {cls.cascade_num_layers}")
        print(f"cascade_dim_feedforward:{cls.cascade_dim_feedforward}")
        print(f"fc_hidden_dim:          {cls.fc_hidden_dim}")
        print(f"fc_hidden_dim_large:    {cls.fc_hidden_dim_large}")
        print(f"log_to_file:            {cls.log_to_file}")
        print(f"log_dir:                {cls.log_dir}")
        print("=" * 50)
