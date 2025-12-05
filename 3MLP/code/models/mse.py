from .computeGraph import Node
import numpy as np

def mse(predictions:Node, targets:Node) -> Node:
    """
    计算均方误差（Mean Squared Error）
    :param predictions: 预测值
    :param targets: 真实值
    :return: 均方误差
    """
    # 确保 predictions 和 targets 都是 Node 对象
    targets = targets if isinstance(targets, Node) else Node(targets)
    
    return (predictions - targets) ** 2