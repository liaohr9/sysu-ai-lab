import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import os
import numpy as np
import tqdm
from termcolor import cprint
import time
import datetime # Added for timestamp
import matplotlib.pyplot as plt

from dataLoader import *
from LeonNet import LeonNet

def train():
    # ---------------------- 导入配置 ---------------------------
    cfg = {
        # data loader settings
        'batch_size': 160,
        'shuffle': True,
        'num_workers': 8,
        
        # model settings
        'num_epochs': 1000,
        'learning_rate': 0.001,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        
        'train_data_path': r'/home/haoran/hd/hr_ai/data/train',
        'test_data_path': r'/home/haoran/hd/hr_ai/data/test',
        # Output directory settings
        'output_root_dir': r'/home/haoran/hd/hr_ai/code/output', # Base directory for all outputs
        'model_filename': 'model.pth',
        'loss_npy_filename': 'epoch_losses.npy',
        'test_accuracy_npy_filename': 'epoch_test_accuracies.npy', # New: for saving test accuracies
        'metrics_plot_filename': 'metrics_plot.png', # Renamed: for combined loss and accuracy plot
        'save_checkpoint_every_n_epochs': 100, # New configuration for checkpoint frequency
    }
    cprint("[INFO] Starting training...", "yellow")
    cprint("-" * 20, "magenta")
    
    device = cfg['device']
    cprint(f"[INFO] Using device: {device}", "yellow")
    
    # ---------------------- 创建输出目录 ---------------------------
    
    current_time_str = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    run_output_dir = os.path.join(cfg['output_root_dir'], current_time_str)
    os.makedirs(run_output_dir, exist_ok=True)
    cprint(f"[INFO] Outputs for this run will be saved in: {run_output_dir}", "yellow")

    tensorboard_log_path = os.path.join(run_output_dir, 'tensorboard_logs')
    os.makedirs(tensorboard_log_path, exist_ok=True)

    model_save_full_path = os.path.join(run_output_dir, cfg['model_filename'])
    loss_npy_full_path = os.path.join(run_output_dir, cfg['loss_npy_filename'])
    test_accuracy_npy_full_path = os.path.join(run_output_dir, cfg['test_accuracy_npy_filename']) # New path
    metrics_plot_full_path = os.path.join(run_output_dir, cfg['metrics_plot_filename']) # Updated path
    
    cprint("-" * 20, "magenta")

    writer = SummaryWriter(log_dir=tensorboard_log_path)
    
    # ----------------------- 数据加载 ---------------------------

    dataset = ChineseMedicineDataset(root_dir=cfg['train_data_path'])
    data_loader = DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=cfg['shuffle'], num_workers=cfg['num_workers'])
    
    testSet = TestDataset(root_dir=cfg['test_data_path'], label2idx=dataset.get_label2idx())
    test_loader = DataLoader(testSet, batch_size=cfg['batch_size'], shuffle=False, num_workers=cfg['num_workers'])
    
    # ---------------------- 模型初始化 ---------------------------

    model = LeonNet()
    model = model.to(device) 
    cprint(f"[INFO] Model initialized", "green")

    optimizer = optim.Adam(model.parameters(), lr=cfg['learning_rate'])
    criterion = nn.CrossEntropyLoss()
    cprint(f"[INFO] Optimizer and loss function initialized", "green")
    
    # ---------------------- 训练循环 ---------------------------

    cprint(f"[INFO] Starting training loop...", "yellow")
    cprint("-" * 20, "magenta")
    losses = []
    test_accuracies = [] # New: list to store test accuracies

    for epoch in tqdm.tqdm(range(cfg['num_epochs'])):
        model.train()
        epoch_loss = 0
        for batch_idx, (images, labels) in enumerate(data_loader):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            writer.add_scalar('Loss/Batch_Train', loss.item(), epoch * len(data_loader) + batch_idx)
            
        avg_loss = epoch_loss / len(data_loader)
        writer.add_scalar('Loss/Epoch_Train', avg_loss, epoch)
        losses.append(avg_loss)
        tqdm.tqdm.write(f"[INFO] Epoch {epoch+1}/{cfg['num_epochs']}, Train Loss: {avg_loss}")

        # --- Test after each epoch ---
        model.eval()
        correct_test = 0
        total_test = 0
        with torch.no_grad():
            for test_images, test_labels in test_loader:
                test_images = test_images.to(device)
                test_labels = test_labels.to(device)
                
                test_outputs = model(test_images)
                _, predicted = torch.max(test_outputs.data, 1)
                
                # print(f"Predicted: {predicted}, \nActual: {test_labels}")
                
                total_test += test_labels.size(0)
                correct_test += (predicted == test_labels).sum().item()
        
        epoch_test_accuracy = 0
        if total_test > 0:
            epoch_test_accuracy = 100 * correct_test / total_test
        test_accuracies.append(epoch_test_accuracy)
        writer.add_scalar('Accuracy/Epoch_Test', epoch_test_accuracy, epoch)
        tqdm.tqdm.write(f"[INFO] Epoch {epoch+1}/{cfg['num_epochs']}, Test Accuracy: {epoch_test_accuracy:.2f}%")
        # --- End Test ---

        if (epoch + 1) % cfg['save_checkpoint_every_n_epochs'] == 0 or (epoch + 1) == cfg['num_epochs']:
            checkpoint_filename = f'model_epoch_{epoch+1}.pth'
            checkpoint_save_full_path = os.path.join(run_output_dir, checkpoint_filename)
            torch.save(model.state_dict(), checkpoint_save_full_path)
            tqdm.tqdm.write(f"[INFO] Checkpoint saved to {checkpoint_save_full_path}")

            # Plot and save the metrics curve up to this epoch
            fig, ax1 = plt.subplots(figsize=(12, 7))
            
            epochs_plotted_range = range(1, len(losses) + 1)

            # Plot Training Loss
            color = 'tab:red'
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss', color=color)
            ax1.plot(epochs_plotted_range, losses, color=color, label='Training Loss')
            ax1.tick_params(axis='y', labelcolor=color)

            # Create a second y-axis for Test Accuracy
            ax2 = ax1.twinx()
            color = 'tab:blue'
            ax2.set_ylabel('Accuracy (%)', color=color)
            ax2.plot(epochs_plotted_range, test_accuracies, color=color, linestyle='--', label='Test Accuracy')
            ax2.tick_params(axis='y', labelcolor=color)

            fig.suptitle(f'Training Loss and Test Accuracy up to Epoch {epoch+1}')
            
            # Combine legends
            lines, labels_ax1 = ax1.get_legend_handles_labels()
            lines2, labels_ax2 = ax2.get_legend_handles_labels()
            ax1.legend(lines + lines2, labels_ax1 + labels_ax2, loc='best')
            
            ax1.grid(True) # Add grid
            
            intermediate_metrics_plot_filename = f'metrics_plot_epoch_{epoch+1}.png'
            intermediate_metrics_plot_full_path = os.path.join(run_output_dir, intermediate_metrics_plot_filename)
            plt.savefig(intermediate_metrics_plot_full_path)
            plt.close(fig) # Close the plot to free up memory
            tqdm.tqdm.write(f"[INFO] Intermediate metrics plot saved to {intermediate_metrics_plot_full_path}")

    # ----------------------- 训练结束 ---------------------------
    writer.close()
    cprint(f"[INFO] TensorBoard logs saved to {tensorboard_log_path}", "green")
    
    torch.save(model.state_dict(), model_save_full_path)
    cprint(f"[INFO] Final model saved to {model_save_full_path}", "green")

    np_losses = np.array(losses)
    np.save(loss_npy_full_path, np_losses)
    cprint(f"[INFO] Epoch losses saved to {loss_npy_full_path}", "green")

    np_test_accuracies = np.array(test_accuracies) # Save test accuracies
    np.save(test_accuracy_npy_full_path, np_test_accuracies)
    cprint(f"[INFO] Epoch test accuracies saved to {test_accuracy_npy_full_path}", "green")
    
    # Save final metrics plot (if not already saved by the checkpoint logic for the last epoch)
    if not ((cfg['num_epochs']) % cfg['save_checkpoint_every_n_epochs'] == 0 or cfg['num_epochs'] == 0) :
        fig, ax1 = plt.subplots(figsize=(12, 7))
        epochs_plotted_range = range(1, len(losses) + 1)

        color = 'tab:red'
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss', color=color)
        ax1.plot(epochs_plotted_range, losses, color=color, label='Training Loss')
        ax1.tick_params(axis='y', labelcolor=color)

        ax2 = ax1.twinx()
        color = 'tab:blue'
        ax2.set_ylabel('Accuracy (%)', color=color)
        ax2.plot(epochs_plotted_range, test_accuracies, color=color, linestyle='--', label='Test Accuracy')
        ax2.tick_params(axis='y', labelcolor=color)
        
        fig.suptitle('Final Training Loss and Test Accuracy')
        lines, labels_ax1 = ax1.get_legend_handles_labels()
        lines2, labels_ax2 = ax2.get_legend_handles_labels()
        ax1.legend(lines + lines2, labels_ax1 + labels_ax2, loc='best')
        ax1.grid(True)
        plt.savefig(metrics_plot_full_path)
        plt.close(fig)
        cprint(f"[INFO] Final metrics plot saved to {metrics_plot_full_path}", "green")
    elif cfg['num_epochs'] > 0 : # If last epoch was a checkpoint epoch, copy the last intermediate plot as final
        last_intermediate_plot_name = f'metrics_plot_epoch_{cfg["num_epochs"]}.png'
        last_intermediate_plot_path = os.path.join(run_output_dir, last_intermediate_plot_name)
        if os.path.exists(last_intermediate_plot_path):
            import shutil
            shutil.copyfile(last_intermediate_plot_path, metrics_plot_full_path)
            cprint(f"[INFO] Final metrics plot (copied from last intermediate) saved to {metrics_plot_full_path}", "green")


    cprint("-" * 20, "magenta")
    cprint("[INFO] Training finished.", "yellow")

if __name__ == "__main__":
    train()