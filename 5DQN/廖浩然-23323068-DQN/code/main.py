import argparse
import gym
import matplotlib.pyplot as plt
import time
import os
from multiprocessing import Process

def draw(train_rewards, test_rewards, save_path):
    """
    绘制训练和测试奖励曲线
    """
    plt.plot(train_rewards, label='train')
    plt.plot(test_rewards, label='test')
    plt.xlabel('episode')
    plt.ylabel('reward')
    plt.legend()
    plt.savefig(os.path.join(save_path, 'reward.png'))
    plt.close()


def run(process_id):
    t = time.time()
    os.makedirs(f"./run/{t}_process_{process_id}", exist_ok=True)
    args = {
        "env_name": "CartPole-v0", # 从 run.txt 确认，无变化
        "seed": 3407,             # 从 run.txt 确认，无变化
        "hidden_size": 256,        # 从 run.txt 确认，无变化
        "lr": 0.005,               # 修改自 run.txt (--lr 5e-3)
        "gamma": 0.98,             # 修改自 run.txt (--gamma 0.98)
        "grad_norm_clip": 10,
        "test": False,             # 从 run.txt 确认，无变化
        "use_cuda": False,         # 修改自 run.txt (--use_cuda False)
        "batch_size": 128,          # 修改自 run.txt (--batch_size 64)

        "epsilon": 0.01,
        
        "target_update": 10,       # 修改自 run.txt (--target_update 10)

        "save_path": f"./run/{t}_process_{process_id}",

        # 新增参数来自 run.txt
        "buffer_size": 10000,      # 新增自 run.txt (--buffer_size 10000)
        "num_episodes": 300,       # 新增自 run.txt (--num_episodes 300)
        "num_test_episodes": 10, # 新增自 run.txt (--num_test_episodes 10)
        "test_every": 1,        # 新增自 run.txt (--test_every 10)
        "min_size": 500            # 新增自 run.txt (--min_size 500)
    }
    env_name = args['env_name']
    env = gym.make(env_name)
    from agent_dir.agent_dqn import AgentDQN
    agent = AgentDQN(env, args)
    train_rewards, test_rewards = agent.run()  # 调用train方法开始训练
    draw(train_rewards, test_rewards, args['save_path'])  # 绘制奖励曲线


if __name__ == '__main__':
    processes = []
    num_processes = 8  # 定义要运行的进程数
    for i in range(num_processes):
        p = Process(target=run, args=(i,))
        processes.append(p)
        p.start()

    for p in processes:
        p.join()
