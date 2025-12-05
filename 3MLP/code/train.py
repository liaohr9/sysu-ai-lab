from dataSet.dataSet import Dataset
from dataSet.dataLoader import DataLoader
from models.computeGraph import Node
from models.mlp import MLP
from models.mse import mse
from models.lr_scheduler import LRScheduler
import os
import time

from termcolor import cprint

import numpy as np
import pandas as pd

from tqdm import tqdm


def train(cfg):
    # 记录当前时间，用于保存模型参数
    cur_time = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    os.makedirs(cfg['save_path_base'] + '/' + cur_time, exist_ok=True)
    
    # 保存模型参数的路径
    latest_model_path = f"{cfg['save_path_base']}/{cur_time}/latest_model.npz"
    best_model_path = f"{cfg['save_path_base']}/{cur_time}/best_model.npz"
    
    # ----------------------- 读取数据集 -----------------------
    full_data = pd.read_csv(cfg['data_path'])
    
    # 根据test_rate划分训练集和测试集
    length = len(full_data)
    train_idx = np.random.choice(length, int(length * (1 - cfg['test_rate'])), replace=False)
    test_idx = np.setdiff1d(np.arange(length), train_idx)
    
    # 初始化数据集和数据加载器
    train_dataset = Dataset(full_data.iloc[train_idx])
    train_dataset.save_normalization_params(cfg['save_path_base'] + '/' + cur_time)
    test_dataset = Dataset(full_data.iloc[test_idx])
    
    train_data_loader = DataLoader(train_dataset, cfg['batch_size'])
    test_data_loader = DataLoader(test_dataset, cfg['batch_size'])
    
    # ----------------------- 定义MLP模型 -----------------------
    mlp = MLP(cfg['in_dim'], cfg['hidden_dims'], cfg['out_dim'])
    cprint(f"[INFO] MLP: initialized", 'green')
    
    # ----------------------- 定义损失函数，这里使用均方误差 -----------------------
    loss_fn = mse
    
    cprint(f"[INFO] Loss function: {loss_fn.__name__}", 'green')
    cprint('-' * 30, 'blue')
    
    # 定义学习率调度器，这里使用指数衰减
    lr_scheduler = LRScheduler(cfg['lr_init'], cfg['lr_decay'], cfg['lr_decay_steps'])
    
    # 用于记录训练和测试的损失
    training_loss = []
    testing_loss = []
    best_loss = float('inf')
    best_model = None
    cprint(f"[INFO] Training started", 'green')
    
    # ----------------------- 训练主循环 -------------------------
    for epoch in tqdm(range(cfg['epochs'])):

        losses = []
        # ---------------------- 训练阶段 ------------------------
        for x_batch, y_batch in train_data_loader:

            pred = mlp(x_batch)
            
            loss = loss_fn(pred, y_batch)
            
            loss.zero_grad()
            
            loss.backward()
            
            lr = lr_scheduler.step()
            for param in mlp.parameters():
                param.data -= lr * param.grad
            
            losses.append(loss.data.mean())
            
        mean_loss = sum(losses) / len(losses)
        if epoch % 10 == 0:
            tqdm.write(f"Epoch {epoch + 1}/{cfg['epochs']}, train loss: {mean_loss}")
        training_loss.append(mean_loss)
        
        # ---------------------- 测试阶段 ------------------------
        test_losses = []
        for x_test_batch, y_test_batch in test_data_loader:
            test_pred = mlp(x_test_batch)
            test_loss = loss_fn(test_pred, y_test_batch)
            test_losses.append(test_loss.data.mean())
        
        mean_test_loss = sum(test_losses) / len(test_losses)
        
        # 每10个epoch打印一次测试损失
        if epoch % 10 == 0:
            tqdm.write(f"Epoch {epoch + 1}/{cfg['epochs']}, test loss: {mean_test_loss}")
        testing_loss.append(mean_test_loss)
        
        # 记录测试结果最好的模型
        if mean_test_loss < best_loss:
            best_loss = mean_test_loss
            best_model = mlp.copy()
            tqdm.write(f"[INFO] Best model updated at epoch {epoch + 1}")
        
        
    # ----------------------- 训练结束 -------------------------
    with open(cfg['log_path'], 'a') as f:
        f.write(f"--- Config ---:\n {cfg}\n")
        f.write(f"---  Loss  ---:\n {training_loss}\n")
        f.write(f"--- Test Loss ---:\n {testing_loss}\n\n")
        
    cprint(f"[INFO] Training completed", 'green')
    cprint('-' * 30, 'blue')
    
    
    # 保存模型参数，下次可以直接load
    mlp.save(latest_model_path)
    cprint(f"[INFO] Model parameters saved at {latest_model_path}", 'green')
    
    best_model.save(best_model_path)
    cprint(f"[INFO] Best model parameters saved at {best_model_path}", 'green')
    
    
    np.savez(
        cfg['save_path_base'] + '/' + cur_time + '/loss.npz',
        training_loss=training_loss,
        testing_loss=testing_loss
    )
            
            