import yaml
import matplotlib.pyplot as plt
import os

# 读取 YAML 文件
def read_yaml(filepath):
    with open(filepath, 'r', encoding='utf-8') as file:
        data = yaml.safe_load(file)
    return data

# 提取数据
def extract_data(data, algorithm, heuristic):
    tasks = []
    times = []
    steps = []
    
    if algorithm in data and heuristic in data[algorithm]:
        for task, values in data[algorithm][heuristic].items():
            tasks.append(task)
            times.append(values['time'] if values['time'] != 'INF' else None)
            steps.append(values['steps'] if values['steps'] != 'INF' else None)
    return tasks, times, steps

# 可视化

def visualize(tasks, times, steps, title):
    if not tasks:
        print(f"Warning: No data to visualize for {title}")
        return

    fig, ax1 = plt.subplots()
    ax1.set_xlabel('Tasks')
    ax1.set_ylabel('Time (s)', color='tab:blue')
    ax1.plot(tasks, times, label='Time', color='tab:blue', marker='o')
    ax1.tick_params(axis='y', labelcolor='tab:blue')

    ax2 = ax1.twinx()
    ax2.set_ylabel('Steps', color='tab:orange')
    ax2.bar(tasks, steps, label='Steps', color='tab:orange', alpha=0.6)
    ax2.tick_params(axis='y', labelcolor='tab:orange')

    plt.title(title)
    fig.tight_layout()
    # plt.show()

    # 处理文件路径和非法字符
    safe_title = title.replace("*", "_")  # 替换非法字符
    save_path = f"result\\visualize\\single\\{safe_title}.jpg"
    os.makedirs(os.path.dirname(save_path), exist_ok=True)  # 确保目录存在
    plt.savefig(save_path)


if __name__ == "__main__":
    # 示例数据
    data = {
        "algorithm_1": {
            "heuristic_1": {
                "task_1": {"time": 0.0202, "steps": 22},
                "task_2": {"time": 0.0034, "steps": 15},
                "task_3": {"time": 501.45, "steps": 61},
                "task_4": {"time": 46.51, "steps": 52},
                "task_5": {"time": 219.98, "steps": 59},
                "task_6": {"time": 1130.20, "steps": 66},
            }
        }
    }

    # 提取数据
    algorithm = "algorithm_1"
    heuristic = "heuristic_1"
    tasks, times, steps = extract_data(data, algorithm, heuristic)

    # 可视化
    title = f"{algorithm} - {heuristic}"
    visualize(tasks, times, steps, title)
    
