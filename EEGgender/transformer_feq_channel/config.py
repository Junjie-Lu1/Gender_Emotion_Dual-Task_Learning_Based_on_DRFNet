"""
配置文件 - Transformer Freq Channel 实验专用配置
"""

class Config:
    learning_rate = 0.001
    batch_size = 512
    epochs = 50
    dropout = 0.4
    weight_decay = 5e-4
    
    random_seed = 42
    
    # Transformer 参数
    d_model = 45
    nhead = 5
    num_layers = 2
    dim_feedforward = 128
    
    unified_dim = 180
    
    log_to_file = True
    log_dir = 'logs'
    
    # 权重保存路径
    weight_dir = 'transformer_feq_channel/weight'
    
    @classmethod
    def display(cls):
        print("=" * 50)
        print("当前配置参数 (Transformer Freq Channel):")
        print("=" * 50)
        print(f"learning_rate:          {cls.learning_rate}")
        print(f"batch_size:             {cls.batch_size}")
        print(f"epochs:                 {cls.epochs}")
        print(f"dropout:                {cls.dropout}")
        print(f"weight_decay:           {cls.weight_decay}")
        print(f"random_seed:            {cls.random_seed}")
        print(f"d_model:                {cls.d_model}")
        print(f"nhead:                  {cls.nhead}")
        print(f"num_layers:             {cls.num_layers}")
        print(f"dim_feedforward:        {cls.dim_feedforward}")
        print(f"unified_dim:            {cls.unified_dim}")
        print(f"log_to_file:            {cls.log_to_file}")
        print(f"log_dir:                {cls.log_dir}")
        print(f"weight_dir:             {cls.weight_dir}")
        print("=" * 50)
