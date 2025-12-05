from .computeGraph import Node
import numpy as np


class Linear:
    """
    线性层（Linear Layer）
    实现线性变换 y = wx + b
    其中 w 是权重矩阵，b 是偏置向量
    """
    def __init__(self, in_dim, out_dim):
        """
        初始化线性层
        :param in_dim: 输入维度
        :param out_dim: 输出维度
        """
        self.in_dim = in_dim
        self.out_dim = out_dim
        
        self.w = Node(np.random.randn(in_dim, out_dim) * 0.01)
        self.b = Node(np.zeros((1, out_dim))) # TODO:是否要（1
        
    def __call__(self, x:Node)->Node:
        """
        前向传播函数
        :param x: 输入数据
        :return: 输出数据
        """
        x = x if isinstance(x, Node) else Node(x)
        return x.dot(self.w) + self.b
    
    def parameters(self):
        """
        获取模型的所有参数
        :return: 参数列表
        """
        return self.w, self.b