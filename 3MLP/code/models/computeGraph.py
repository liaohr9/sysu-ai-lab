import numpy as np
import os


# import logging
# import os

# # 设置日志文件路径
# log_dir = r'C:\Users\19912\Desktop\AI\MLP\log'
# os.makedirs(log_dir, exist_ok=True)
# log_file = os.path.join(log_dir, 'debug.log')

class Node:
    """
    计算图节点类
    
    注意：每一个任何的操作都是一个节点，包括加减乘除、矩阵乘法、均值、ReLU等
    这些操作都是通过__add__、__sub__、__mul__等方法实现的，自动构建计算图
    构造出来的是一个有向无环图（DAG），每个节点代表一个操作，边代表数据流动
    
    节点包含数据、梯度、操作类型和前驱节点
    :attribute data: 节点的数据
    :attribute grad: 节点的梯度
    :attribute prev: 前驱节点集合
    :attribute op: 操作类型(debug时使用)
    :attribute _backward: 反向传播函数(这个函数会在反向传播时被调用)
    
    节点method定义了各种操作的前向传播和反向传播
    """
    def __init__(self, data, prevs=(), op=''):
        self.data = data
        self.grad = np.zeros_like(data)
        self._backward = lambda: None
        self.prev = set(prevs)
        self.op = op
        
    def __add__(self, other):
        other = other if isinstance(other, Node) else Node(other) # 将其他类型转换为Node
        out = Node(self.data + other.data, (self, other), '+')
        def _backward():
            self.grad = self.grad + Node.unbroadcast(out.grad, self.data.shape)
            other.grad = other.grad + Node.unbroadcast(out.grad, other.data.shape)
        out._backward = _backward
        return out
    
    def __sub__(self, other):
        other = other if isinstance(other, Node) else Node(other)
        out = Node(self.data - other.data, (self, other), '-')
        def _backward():
            self.grad = self.grad + Node.unbroadcast(out.grad, self.data.shape)
            other.grad = other.grad - Node.unbroadcast(out.grad, other.data.shape)
        out._backward = _backward
        return out
    
    def __radd__(self, other):
        return self + other

    def __rsub__(self, other):
        other = other if isinstance(other, Node) else Node(other)
        out = Node(other.data - self.data, (self, other), '-')
        def _backward():
            self.grad = self.grad - Node.unbroadcast(out.grad, self.data.shape)
            other.grad = other.grad + Node.unbroadcast(out.grad, other.data.shape)
        out._backward = _backward
        return out

    
    def __mul__(self, other):
        other = other if isinstance(other, Node) else Node(other)
        out = Node(self.data * other.data, (self, other), '*')
        def _backward():
            self.grad = self.grad + Node.unbroadcast(out.grad * other.data, self.data.shape)
            other.grad = other.grad + Node.unbroadcast(out.grad * self.data, other.data.shape)  
        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self * other

    
    def __pow__(self, power):
        assert isinstance(power, (int, float)), "Power must be a number"
        out = Node(self.data ** power, (self,), f'**{power}')
        def _backward():
            self.grad = self.grad + power * (self.data ** (power - 1)) * Node.unbroadcast(out.grad, self.data.shape)
        out._backward = _backward
        return out
    
    def dot(self, other):
        other = other if isinstance(other, Node) else Node(other)
        out = Node(self.data @ other.data, (self, other), 'dot')
        def _backward():
            self.grad = self.grad + out.grad @ other.data.T
            other.grad = other.grad + self.data.T @ out.grad
        out._backward = _backward
        return out
    
    def mean(self):
        out = Node(self.data.mean(), (self,), 'mean')

        def _backward():
            # 均值对每个元素的导数都是 1/N
            grad = out.grad / self.data.size
            self.grad += np.ones_like(self.data) * grad

        out._backward = _backward
        return out

    
    def ReLU(self):
        out = Node(np.maximum(0, self.data), (self,), 'ReLU')
        def _backward():
            self.grad = self.grad + (out.data > 0) * out.grad
        out._backward = _backward
        return out
    
    def sigmoid(self):
        out = Node(1 / (1 + np.exp(-self.data)), (self,), 'sigmoid')
        def _backward():
            self.grad = self.grad + out.data * (1 - out.data) * out.grad
        out._backward = _backward
        return out
    
    def backward(self):
        # 拓扑排序
        visited = set()
        order = []
        def dfs(node):
            """
            深度优先遍历，拓扑排序
            其实是通过dfs的回溯来确认“不再有依赖”的节点
            """
            if node in visited:
                return
            visited.add(node)
            for prev in node.prev:
                dfs(prev)
            order.append(node)
        dfs(self)
        
        order.reverse()
        
        self.grad = np.ones_like(self.data) # 设置输出节点的梯度为1
        
        for node in order:
            node._backward()
            
        
    def zero_grad(self):
        self.grad = np.zeros_like(self.data)
        for prev in self.prev:
            prev.zero_grad()
            
    @staticmethod
    def unbroadcast(grad, target_shape):
        """
        如果grad的形状比target_shape大，则将grad的多余维度进行求和
        """
        while len(grad.shape) > len(target_shape):
            grad = grad.sum(axis=0)
        for i, (g_dim, t_dim) in enumerate(zip(grad.shape, target_shape)):
            if g_dim != t_dim:
                grad = grad.sum(axis=i, keepdims=True)
        return grad

    

    # # 配置 logging
    # logging.basicConfig(
    #     filename=log_file,
    #     filemode='w',  # 每次运行覆盖旧文件，也可以用 'a' 追加
    #     level=logging.DEBUG,
    #     format='%(message)s'  # 只打印消息本体
    # )

    # def debug(self, indent=0):
    #     """
    #     输出节点调试信息到日志，格式简洁美观
    #     """
    #     prefix = '  ' * indent
    #     op_str = f"{self.op}"  # 操作名左对齐，占 6 字符宽
    #     data_str = f"{str(self.data):5}"  # 数据简短显示
    #     grad_str = f"{str(self.grad):<5}"  # 梯度简短显示
    #     logging.debug(f"{prefix}{op_str} | data: {data_str} | grad: {grad_str}")
    #     for prev in self.prev:
    #         prev.debug(indent + 1)