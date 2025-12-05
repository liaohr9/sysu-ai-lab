import numpy as np
import pandas as pd
from .normalizer import Normalizer
from termcolor import cprint

class Dataset:
    def __init__(self, data):
        '''
        数据集初始化
        :attr data: 数据集
        :attr features: 特征数据
        :attr target: 目标变量
        :attr normalizer: 归一化器
        '''
        self.data = data
        self.features = self.data[['longitude', 'latitude', 'housing_age', 'homeowner_income']].values
        self.target = self.data['house_price'].values
        
        cprint(f"[DATA] data loaded, len: {len(self.data)}", 'green')
        
        self.fit_normalizer()
        cprint(f"[DATA] data normalized", 'green')

    def __len__(self):
        '''
        获取数据集的长度
        :return: 数据集长度
        '''
        return len(self.features)

    def __getitem__(self, index):
        '''
        获取指定索引的数据
        :param index: 数据索引
        :return: 特征和目标变量
        '''
        return self.features[index], self.target[index]
    
    def fit_normalizer(self):
        '''
        计算数据的均值和标准差
        :return: None
        '''
        self.features_normalizer = Normalizer(self.features)
        self.features_normalizer.fit()
        self.features = self.features_normalizer.norm()
        self.target_normalizer = Normalizer(self.target.reshape(-1, 1))
        self.target_normalizer.fit()
        self.target = self.target_normalizer.norm()
        
    def save_normalization_params(self, path):
        '''
        保存均值和标准差到文件
        :param path: 文件路径
        :return: None
        '''
        self.features_normalizer.save_parameters(path + '/features_normalizer.npz')

        self.target_normalizer.save_parameters(path + '/target_normalizer.npz')
        
        cprint(f"[DATA] Normalization parameters saved at {path}", 'green')
        
