from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from torchvision import transforms
import os
import tqdm
from PIL import Image
from termcolor import cprint

class ChineseMedicineDataset(Dataset):
    def __init__(self, root_dir):
        """
        初始化数据加载器类。
        Args:
            root_dir (str): 数据集的根目录路径。该目录应包含按类别组织的子目录。
        Attributes:
            root_dir (str): 数据集的根目录路径。
            transform (callable): 数据预处理变换函数。
            data (list): 存储加载的图像数据的列表。
            labels (list): 存储对应图像标签的列表。
            label2idx (dict): 类别名称到索引的映射字典。
        """
        self.root_dir = root_dir
        self.data = []
        self.labels = []
        self.label2idx = {name: idx for idx, name in enumerate(sorted(os.listdir(self.root_dir)))}
        self.transform = transforms.ToTensor()
        self._load_data()
        
        cprint(f"[DATA] train data loaded from {self.root_dir}", "green")
        cprint(f"[DATA] {len(self.data)} images loaded!", "green")
        cprint(f"[DATA] {len(self.label2idx)} classes found", "green")
        cprint(f"[DATA] {self.label2idx}", "green")
        cprint("-" * 20, "magenta")

    def _load_data(self):
        # 文件夹名就是y_gt
        for label in os.listdir(self.root_dir):
            label_dir = os.path.join(self.root_dir, label)
            if not os.path.isdir(label_dir):
                continue
            for img_name in os.listdir(label_dir):
                img_path = os.path.join(label_dir, img_name)
                if not img_path.lower().endswith(('.jpg')):
                    continue
                self.data.append(img_path)
                self.labels.append(self.label2idx[label])
                
    def get_label2idx(self):
        """
        获取标签到索引的映射字典。
        Returns:
            dict: 标签到索引的映射字典。
        """
        return self.label2idx

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path = self.data[idx]
        label = self.labels[idx]
        image = Image.open(img_path).convert("RGB")
        return self.transform(image), label

class TestDataset(Dataset):
    def __init__(self, root_dir, label2idx):
        """
        初始化测试数据集。
        Args:
            root_dir (str): 测试数据集的根目录路径。
            label2idx (dict): 标签到索引的映射字典。
        """
        self.root_dir = root_dir
        self.label2idx = label2idx
        self.data = []
        for file in os.listdir(root_dir):
            if file.endswith('.jpg'):
                self.data.append(os.path.join(root_dir, file))
        
        self.transform = transforms.ToTensor()
        self.labels = [self.label2idx[file.split('0')[0]] for file in os.listdir(root_dir) if file.endswith('.jpg')]
        
        cprint(f"[DATA] test data loaded from {root_dir}", "green")
        cprint(f"[DATA] {len(self.data)} images loaded!", "green")
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img_path = self.data[idx]
        label = self.labels[idx]
        image = Image.open(img_path).convert("RGB")
        return self.transform(image), label
        
        