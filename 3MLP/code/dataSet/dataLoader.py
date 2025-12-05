import numpy as np

class DataLoader:
    def __init__(self, dataset, batch_size=32, shuffle=True):
        '''
        数据加载器，负责将数据集分批次加载
        :param dataset: 数据集对象
        :param batch_size: 批次大小
        :param shuffle: 是否打乱数据
        '''
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indices = np.arange(len(dataset))
        self.current_idx = 0

    def __iter__(self):
        '''
        初始化迭代器，打乱数据索引
        :return: self
        '''
        if self.shuffle:
            np.random.shuffle(self.indices)
        self.current_idx = 0
        return self

    def __next__(self):
        '''
        获取下一个批次的数据
        :return: 特征和目标变量的批次数据
        '''
        if self.current_idx >= len(self.indices):
            raise StopIteration
        batch_indices = self.indices[self.current_idx:self.current_idx + self.batch_size]
        batch_features = []
        batch_targets = []
        for idx in batch_indices:
            x, y = self.dataset[idx]
            batch_features.append(x)
            batch_targets.append(y)
        self.current_idx += self.batch_size
        return np.array(batch_features), np.array(batch_targets)
