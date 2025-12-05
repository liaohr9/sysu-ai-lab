from .linear import Linear
import numpy as np

class MLP:
    """
    多层感知机（MLP）模型
    每一层都是一个linear对象
    """
    def __init__(self, in_dim, hidden_dims, out_dim):
        """
        初始化MLP模型
        :param in_dim: 输入维度
        :param hidden_dims: 隐藏层维度列表
        :param out_dim: 输出维度
        """
        
        self.in_dim = in_dim
        self.hidden_dims = hidden_dims # 是一个列表
        self.out_dim = out_dim
        self.layers = []
        
        dims = [in_dim] + hidden_dims + [out_dim]
        
        # 根据输入和输出维度创建线性层
        for i in range(len(dims) - 1):
            layer = Linear(dims[i], dims[i + 1])
            self.layers.append(layer)
    
        
    def __call__(self, x):
        """
        前向传播函数
        :param x: 输入数据
        :return: 输出数据
        """
        for i in range(len(self.layers)):
            x = self.layers[i](x)
            if i < len(self.layers) - 1:
                x = x.ReLU()
        return x
                
    def parameters(self):
        """
        获取模型的所有参数
        :return: 参数列表
        """
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params
    
    def copy(self):
        """
        复制模型，用于保存和加载模型
        使用深拷贝，确保复制的模型和原模型没有共享参数
        :return: 复制的模型
        """
        new_mlp = MLP(self.in_dim, self.hidden_dims, self.out_dim)
        for i, layer in enumerate(self.layers):
            new_layer = new_mlp.layers[i]
            for p, new_p in zip(layer.parameters(), new_layer.parameters()):
                new_p.data = p.data.copy()
        return new_mlp
    
    def save(self, path):
        """
        保存模型参数到指定路径
        :param path: 保存路径
        """
        param_data = [p.data for p in self.parameters()]
        np.savez(path, *param_data)

    def load(self, path):
        """
        从指定路径加载模型参数
        :param path: 加载路径
        """
        loaded = np.load(path)
        params = self.parameters()
        
        for i, p in enumerate(params):
            arr = loaded[f'arr_{i}']
            if arr.shape != p.data.shape:
                raise ValueError(
                    f"[ShapeMismatch] param {i}: expected shape {p.data.shape}, got {arr.shape}"
                )
            p.data = arr
        