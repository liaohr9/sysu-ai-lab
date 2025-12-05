import random
import numpy as np
import torch
from torch import nn, optim
import torch.nn.functional as F
from agent_dir.agent import Agent
from collections import deque
from tqdm import tqdm  # Import tqdm for progress tracking

# 定义Q网络
class QNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)  # 输入层到隐藏层
        self.fc2 = nn.Linear(hidden_size, output_size)  # 隐藏层到输出层
        self.relu = nn.ReLU()  # 激活函数

    def forward(self, x):
        x = self.relu(self.fc1(x))  # 输入经过隐藏层和激活函数
        return self.fc2(x)  # 输出层

# 定义经验回放缓冲区
class ReplayBuffer:
    def __init__(self, buffer_size):
        self.buffer = deque(maxlen=buffer_size)  # 使用双端队列存储经验

    def __len__(self):
        return len(self.buffer)  # 返回缓冲区大小

    def push(self, state, action, reward, next_state, done):
        # 将经验存入缓冲区
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        # 随机采样一批经验
        sampled_batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*sampled_batch)
        states = torch.tensor(states, dtype=torch.float)
        actions = torch.tensor(actions, dtype=torch.int64).view(-1, 1)
        rewards = torch.tensor(rewards, dtype=torch.float).view(-1, 1)
        next_states = torch.tensor(next_states, dtype=torch.float)
        dones = torch.tensor(dones, dtype=torch.float).view(-1, 1)
        return states, actions, rewards, next_states, dones

    def clean(self):
        # 清空缓冲区
        self.buffer.clear()

    def size(self):
        # 返回缓冲区大小
        return len(self.buffer)

# 定义DQN智能体
class AgentDQN(Agent):
    def __init__(self, env, args):
        """
        初始化DQN智能体
        """
        # 调用父类初始化
        super(AgentDQN, self).__init__(env)
        self.env = env
        self.arg = args

        # 环境相关参数
        self.state_dim = env.observation_space.shape[0]  # 状态维度
        self.action_dim = env.action_space.n  # 动作维度

        # 超参数
        self.hidden_size = self.arg['hidden_size']  # 隐藏层大小
        self.lr = self.arg['lr']  # 学习率
        self.gamma = self.arg['gamma']  # 折扣因子
        self.epsilon = self.arg['epsilon']  # 探索率
        self.target_update = self.arg['target_update']  # 目标网络更新频率
        self.batch_size = self.arg['batch_size']  # 批量大小
        self.num_episodes = self.arg['num_episodes']  # 训练轮数
        self.num_test_episodes = self.arg['num_test_episodes']  # 测试轮数
        self.min_size = self.arg['min_size']  # 最小缓冲区大小

        # 设备选择
        self.device = "cuda" if self.arg['use_cuda'] and torch.cuda.is_available() else "cpu"

        # 网络相关
        self.q_net = QNetwork(self.state_dim, self.hidden_size, self.action_dim).to(self.device)  # Q网络
        self.target_net = QNetwork(self.state_dim, self.hidden_size, self.action_dim).to(self.device)  # 目标网络
        self.target_net.load_state_dict(self.q_net.state_dict())  # 同步目标网络参数
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=self.lr)  # 优化器
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='max', factor=0.999, patience=5, min_lr=1e-5
        )  

        # 经验回放缓冲区
        self.replay_buffer = ReplayBuffer(self.arg['buffer_size'])  # 初始化缓冲区

        self.count = 0  # 计数器

    def init_game_setting(self):
        """
        测试时初始化游戏设置
        """
        pass

    def run(self):
        """
        实现训练算法
        """
        train_rewards = []  # 记录训练奖励
        test_rewards = []  # 记录测试奖励
        for i in tqdm(range(self.num_episodes), desc="Training Progress"):
            state = self.env.reset()[0]  # 重置环境
            episode_reward = 0  # 当前回合奖励
            done = False
            while not done:
                action = self.make_action(state)  # 选择动作
                next_state, reward, terminated, truncated, _ = self.env.step(action)  # 执行动作
                done = terminated or truncated  # 判断是否结束
                self.replay_buffer.push(state, action, reward, next_state, done)  # 存储经验
                state = next_state
                episode_reward += reward
                if self.replay_buffer.size() >= self.min_size:
                    # 从缓冲区采样并训练
                    states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
                    self.train(states, actions, rewards, next_states, dones)
            train_rewards.append(episode_reward)
            self.scheduler.step(episode_reward)  # 更新学习率
            tqdm.write(f'Episode {i}: reward {episode_reward}')

            # 每10次训练后进行测试
            if (i + 1) % self.arg['test_every'] == 0:
                avg_test_reward = self.test_model(num_test_episodes=self.num_test_episodes)
                test_rewards.append(avg_test_reward)
                tqdm.write(f'Test after Episode {i + 1}: avg reward {avg_test_reward:.2f}')

        return train_rewards, test_rewards  # 返回训练和测试历史

    def make_action(self, obs):
        """
        根据当前状态选择动作
        """
        if np.random.rand() < self.epsilon:
            # 随机选择动作（探索）
            return np.random.randint(self.action_dim)
        else:
            # 根据Q网络选择动作（利用）
            obs = torch.FloatTensor(obs).to(self.device)
            with torch.no_grad():
                q_values = self.q_net(obs)
            action = torch.argmax(q_values).item()
            return action

    def train(self, states, actions, rewards, next_states, dones):
        """
        训练Q网络
        """
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # 当前Q值
        q_values = self.q_net(states).gather(1, actions)
        # 目标Q值
        best_actions = self.q_net(next_states).argmax(dim=1).view(-1, 1)
        max_next_q = self.target_net(next_states).gather(1, best_actions)
        TD_targets = rewards + self.gamma * max_next_q * (1 - dones)

        # 计算损失并优化
        loss = F.mse_loss(q_values, TD_targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # 更新目标网络
        self.count += 1
        if self.count % self.target_update == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

    def test_model(self, num_test_episodes=10):
        """
        测试模型并返回平均奖励
        """
        total_reward = 0
        original_epsilon = self.epsilon  # 保存原始epsilon
        self.epsilon = 0  # 测试时禁用探索

        for _ in range(num_test_episodes):
            state = self.env.reset()[0]
            episode_reward = 0
            done = False
            while not done:
                action = self.make_action(state)  # 使用test=True确保不随机
                next_state, reward, terminated, truncated, _ = self.env.step(action)
                done = terminated or truncated
                state = next_state
                episode_reward += reward
            total_reward += episode_reward

        self.epsilon = original_epsilon  # 恢复epsilon
        return total_reward / num_test_episodes
