import numpy as np
import pickle as pkl


class Normalizer:
    def __init__(self, data):
        self.data = data
        self.mean = None
        self.std = None

    def fit(self):
        """
        计算数据的均值和标准差
        """
        self.mean = np.mean(self.data, axis=0)
        self.std = np.std(self.data, axis=0)
        # self.save_parameters()      
        

    def norm(self):
        """
        对数据进行归一化处理
        """
        if self.mean is None or self.std is None:
            raise ValueError("Normalizer not fitted yet. Call fit() before transform().")
        
        return (self.data - self.mean) / self.std

    def inorm(self, normalized_data):
        """
        将归一化的数据转换回原始数据
        """
        if self.mean is None or self.std is None:
            raise ValueError("Normalizer not fitted yet. Call fit() before inverse_transform().")
        
        return normalized_data * self.std + self.mean
    
    def save_parameters(self, path):
        """
        保存均值和标准差到文件
        """
        # 储存成npy格式
        np.savez(path, mean=self.mean, std=self.std)
        