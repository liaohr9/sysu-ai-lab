import numpy as np

class LRScheduler:
    """
    学习率调度器
    用于动态调整学习率
    """
    def __init__(self, initial_lr, decay_rate=0.999, decay_steps=600):
        """ 
        初始化学习率调度器
        :param initial_lr: 初始学习率
        :param decay_rate: 衰减率
        :param decay_steps: 衰减步数
        """
        self.learning_rate = initial_lr
        self.decay_rate = decay_rate
        self.decay_steps = decay_steps
        self.global_step = 0
        self.lr_history = []
        
    def step(self):
        """
        更新学习率
        """
        self.global_step += 1
        if self.global_step % self.decay_steps == 0:
            self.learning_rate *= self.decay_rate
        self.lr_history.append(self.learning_rate)
        return self.learning_rate