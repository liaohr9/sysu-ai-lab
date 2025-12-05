from dataSet.dataSet import Dataset
from dataSet.dataLoader import DataLoader
from models.computeGraph import Node
from termcolor import cprint
from tqdm import tqdm
import time
import numpy as np



def test_dataset():
    epochs = 10
    batch_size = 1
    dataset = Dataset(r'C:\Users\19912\Desktop\AI\MLP\code\data\MLP_data.csv')
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    cprint("Testing dataset length...", 'green')
    
    # cprint(f"Dataset length: {dataset.len()}", 'green')
    
    
    for epoch in range(epochs):
        for X_batch, y_batch in dataloader:
            # X_batch, y_batch 是 numpy 数组
            # 传入你的 forward，计算 loss，backward，更新
            cprint(X_batch, 'yellow')
            cprint(y_batch, 'green')
            
            print('-' * 20)
            
            time.sleep(0.1)  # 模拟训练时间
            
    
    
def test_compute_graph():
    cprint("Test + ing", 'blue')
    # 单个测试每种运算
    a = Node(np.array([1, 2, 3]), op='+')
    b = Node(np.array([4, 5, 6]), op='+')
    
    c = a + b
    
    c.backward()
    # cprint(c.grad, 'green')
    assert np.array_equal(c.data, np.array([5, 7, 9])), "Data mismatch for addition"
    assert np.array_equal(c.grad, np.array([1, 1, 1])), "Gradient mismatch for addition"
    
    assert np.array_equal(a.data, np.array([1, 2, 3])), "Data mismatch for a in addition"
    assert np.array_equal(a.grad, np.array([1, 1, 1])), "Gradient mismatch for a in addition"
    
    assert np.array_equal(b.data, np.array([4, 5, 6])), "Data mismatch for b in addition"
    assert np.array_equal(b.grad, np.array([1, 1, 1])), "Gradient mismatch for b in addition"
    
    cprint("Test + passed", 'green')
    
    cprint("Test - ing", 'blue')
    # 单个测试每种运算
    a = Node(np.array([1, 2, 3]), op='-')
    b = Node(np.array([4, 5, 6]), op='-')
    
    c = a - b
    
    c.backward()

    assert np.array_equal(c.data, np.array([-3, -3, -3])), "Data mismatch for subtraction"
    assert np.array_equal(c.grad, np.array([1, 1, 1])), "Gradient mismatch for subtraction"
    assert np.array_equal(a.data, np.array([1, 2, 3])), "Data mismatch for a in subtraction"
    assert np.array_equal(a.grad, np.array([1, 1, 1])), "Gradient mismatch for a in subtraction"
    assert np.array_equal(b.data, np.array([4, 5, 6])), "Data mismatch for b in subtraction"
    assert np.array_equal(b.grad, np.array([-1, -1, -1])), "Gradient mismatch for b in subtraction"
    
    cprint("Test - passed", 'green')
    
    
    cprint("Test * ing", 'blue')
    # 单个测试每种运算
    a = Node(np.array([1, 2, 3]), op='*')
    b = Node(np.array([4, 5, 6]), op='*')
    
    c = a * b
    c.backward()
    
    assert np.array_equal(c.data, np.array([4, 10, 18])), "Data mismatch for multiplication"
    assert np.array_equal(c.grad, np.array([1, 1, 1])), "Gradient mismatch for multiplication"
    
    assert np.array_equal(a.data, np.array([1, 2, 3])), "Data mismatch for a in multiplication"
    assert np.array_equal(a.grad, np.array([4, 5, 6])), "Gradient mismatch for a in multiplication"
    
    assert np.array_equal(b.data, np.array([4, 5, 6])), "Data mismatch for b in multiplication"
    assert np.array_equal(b.grad, np.array([1, 2, 3])), "Gradient mismatch for b in multiplication"
    
    cprint("Test * passed", 'green')
    
    
    cprint("Test @ ing", 'blue')
    # 构造输入
    a = Node(np.array([[1, 2], [3, 4]]), op='@')
    b = Node(np.array([[2, 3], [4, 5]]), op='@')
    c = Node(np.array([[3, 4], [5, 6]]), op='@')

    # 计算链式矩阵乘法
    d = a.dot(b).dot(c)

    # 反向传播
    d.backward()

    # 前向结果
    assert np.array_equal(d.data, np.array([[95, 118], [211, 262]])), "Forward result mismatch"
    assert np.array_equal(d.grad, np.array([[1, 1], [1, 1]])), "Gradient of output mismatch"

    # a 的梯度
    assert np.array_equal(a.grad, np.array([[47, 83], [47, 83]])), "a gradient mismatch"

    # b 的梯度
    assert np.array_equal(b.grad, np.array([[28, 44], [42, 66]])), "b gradient mismatch"

    # c 的梯度
    assert np.array_equal(c.grad, np.array([[32, 32], [42, 42]])), "c gradient mismatch"

    cprint("Test @ passed", 'green')
    
    
    cprint("Test ** ing", 'blue')
    # 单个测试每种运算
    a = Node(np.array(3), op='**')
    
    b = a ** 2
    b.backward()
      
    assert np.array_equal(b.data, np.array(9)), "Data mismatch for power"
    assert np.array_equal(b.grad, np.array(1)), "Gradient mismatch for power"
    
    assert np.array_equal(a.data, np.array(3)), "Data mismatch for a in power"
    assert np.array_equal(a.grad, np.array(6)), "Gradient mismatch for a in power"
    
    cprint("Test ** passed", 'green')
    
    cprint("Test ReLU ing", 'blue')
    # 单个测试每种运算
    a = Node(np.array([-1, 2, -3]), op='ReLU')
    b = a.ReLU()  # Assuming relu() method exists in Node class
    b.backward()
    
    assert np.array_equal(b.data, np.array([0, 2, 0])), "Data mismatch for ReLU"
    assert np.array_equal(b.grad, np.array([1, 1, 1])), "Gradient mismatch for ReLU"
    
    assert np.array_equal(a.data, np.array([-1, 2, -3])), "Data mismatch for a in ReLU"
    assert np.array_equal(a.grad, np.array([0, 1, 0])), "Gradient mismatch for a in ReLU"
    
    cprint("Test ReLU passed", 'green')
    
    cprint("All tests completed", 'blue')
    
    
    
            
if __name__ == "__main__":
    # test_dataset()
    
    test_compute_graph()