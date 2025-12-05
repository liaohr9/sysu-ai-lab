from termcolor import cprint

from train import train


cfg = {
    'mode': 'train',
    'data_path': r"C:\Users\19912\Desktop\AI\MLP\code\data\MLP_data.csv",
    'save_path_base': r"C:\Users\19912\Desktop\AI\MLP\code\output",
    'log_path': r"C:\Users\19912\Desktop\AI\MLP\code\log\train.log",
    
    
    'lr_init': 0.005,
    'lr_decay': 0.999,
    'lr_decay_steps': 600,
    
    'epochs': 1000,
    'batch_size': 48,
    'test_rate': 0.2,
    
    'in_dim': 4,
    'out_dim': 1,
    'hidden_dims':[128, 32],
    
}

def main():
    # 打印配置参数，用以确认
    for key, value in cfg.items():
        cprint(f"{key}: {value}", 'yellow')
    cprint('-' * 30, 'blue')
    if cfg['mode'] == 'train':
        cprint(f"[INFO] Training mode", 'green')
        # 训练模式
        train(cfg)
    
        
if __name__ == "__main__":
    main()