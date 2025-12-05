import numpy as np
from termcolor import cprint
from tqdm import tqdm
import random
import matplotlib.pyplot as plt
import time

from cfg import *

class GeneticAlgTSP:
    def __init__(self, cfg):
        """
        构造函数:
          - 读取 TSP 数据文件, 将城市坐标存储到 self.cities (建议用 numpy 数组存储)
          - 初始化种群, 存储到 self.population
        """
        cprint("[INFO] loading config...", "blue")
        self.load_cfg(cfg)
        cprint(f"[INFO] cfg loaded!", "green")

        cprint("[INFO] Loading TSP data...", "blue")
        self.cities = self.load_tsp(self.cfg["tsp_file"])
        cprint(f"[INFO] cities loaded!! shape: {self.cities.shape}", "green")

        self.n = self.cities.shape[0]  # 城市数量

        cprint("[INFO] Initializing population...", "blue")
        self.population = self.initialize_population()
        cprint(f"[INFO] Population initialized!! size: {self.pop_size}", "green")
        
        self.record = []  # 记录每次迭代的适应度值

        self.iterate()

    def load_tsp(self, filename):
        """
        读取 .tsp 文件并解析城市坐标。
        返回值:
        - cities: np.array，每行表示一个城市的编号、x 坐标和 y 坐标
        """
        cities = []
        with open(filename, "r") as file:
            lines = file.readlines()

        node_section = False
        for line in lines:
            line = line.strip()
            if line.startswith("NODE_COORD_SECTION"):
                node_section = True
                continue
            if line == "EOF":
                break
            if node_section:
                parts = line.split()
                if len(parts) == 3:  # 城市编号, x, y
                    # city_id, x, y = int(parts[0]), float(parts[1]), float(parts[2])
                    # cities.append((city_id, x, y))
                    x, y = float(parts[1]), float(parts[2])
                    cities.append((x, y))

        return np.array(cities)

    def load_cfg(self, cfg):
        """
        加载配置文件，设置种群大小、选择模式等参数。
        返回值:
        - cfg: dict, 配置参数
        """
        self.cfg = cfg
        self.debug = cfg["debug"]
        self.pop_size = cfg["pop_size"]
        self.selete_mode = cfg["selete_mode"]
        self.chosen_rate = cfg["chosen_rate"]
        self.num_iterations = cfg["num_iterations"]
        self.mutation_rate = cfg["mutation_rate"]

    def initialize_population(self):
        """
        初始化种群：
          - 根据城市数量生成随机排列，每个排列代表一个旅行路径
          - 返回一个种群列表，每个个体为一个 [1, 2, ..., n] 的排列 (城市编号从1开始)
        """
        population = []
        cnt = 0
        size = self.pop_size
        while cnt < size:
            individual = np.random.permutation(self.n) + 1
            # 确保个体不重复
            if not any(np.array_equal(individual, ind) for ind in population):
                population.append(individual)
                cnt += 1

        return population

    def fitness(self, individual):
        """
        计算个体适应度：
          - 适应度可以定义为路径总长度的倒数
          - 假设 self.cities 数组中城市坐标位于第二和第三列 (索引 1 和 2)
          - 个体为城市编号的排列, 编号从1开始, 所以需要转换为索引
        """
        total_distance = 0.0
        for i in range(self.n):
            # 计算从当前城市到下一个城市的距离，最后一个城市返回第一个城市
            city1 = individual[i] - 1
            city2 = individual[(i + 1) % self.n] - 1  # 循环回到起点
            # 获取城市坐标
            coord1 = self.cities[city1, 0:2]
            coord2 = self.cities[city2, 0:2]
            dist = np.linalg.norm(coord1 - coord2)  # 欧几里得距离
            total_distance += dist
        # 返回倒数作为适应度（距离越短适应度越高）
        return total_distance

    def selection_(self):
        """
        选择操作：采用轮盘赌选择，根据适应度值选取种群中的个体生成新种群.
        返回选中的种群列表, 大小与原种群相同.
        """

        def softmax(x, tau=1.0):
            """
            Softmax 函数：将适应度值转换为概率分布.
            """
            e_x = np.exp((x - np.max(x)) / tau)
            return e_x / e_x.sum(axis=0)

        def linear(x):
            """
            线性函数：将适应度值转换为概率分布.
            """
            return x / np.sum(x)
        distance = np.array([self.fitness(ind) for ind in self.population])
        num_selected = int(self.chosen_rate * self.pop_size)
        selected_indices = np.argsort(distance)[:num_selected]
        selected_population = [self.population[i] for i in selected_indices]
        
        best_this = distance[selected_indices[0]]
        self.record.append(best_this)  # 记录当前种群的最优适应度
        
        if self.best_dist > best_this:
            self.best_dist = best_this
            self.best_solution = self.population[selected_indices[0]]
        
        return selected_population

    def selection(self):
        # 计算所有个体的距离
        distances = np.array([self.fitness(ind) for ind in self.population])
        
        # 找出当前最优个体
        best_idx = np.argmin(distances)
        best_this = distances[best_idx]
        self.record.append(best_this)
        
        if self.debug:
            cprint(f"[BEST]  {best_this}", "yellow")

        # 更新全局最优解
        if not hasattr(self, "best_dist") or best_this < self.best_dist:
            self.best_dist = best_this
            self.best_solution = np.array(self.population[best_idx])
        
        # 选择部分使用排序选择方式
        num_selected = int(self.chosen_rate * self.pop_size)
        elite_count = min(5, num_selected)  # 保留少量精英
        
        # 精英直接选择
        elite_indices = np.argsort(distances)[:elite_count]
        selected_population = [self.population[i].copy() for i in elite_indices]
        
        # 剩余部分使用轮盘赌选择
        remaining = num_selected - elite_count
        if remaining > 0:
            # 距离越短，适应度越高，所以使用倒数
            fitness_vals = 1.0 / (distances + 1e-10)  # 防止除零
            probs = fitness_vals / np.sum(fitness_vals)
            
            # 轮盘赌选择
            indices = np.random.choice(
                range(len(self.population)), 
                size=remaining, 
                replace=True, 
                p=probs
            )
            for idx in indices:
                selected_population.append(self.population[idx].copy())
        
        return selected_population

    def reproduce(self, parent1, parent2):
        """
        交叉操作：使用部分映射交叉(PMX)生成新个体.
          - 随机选取一个交叉区间, 将父代的一部分直接复制到子代中.
          - 处理剩余部分, 保证子代为有效排列.
        """
        def ox(parent1, parent2):  
            size = len(parent1)
            # child1 = child2 = [None] * size
            
            child1 = [None] * size
            child2 = [None] * size            
            
            # 随机选择交叉区间的起始和结束索引
            start, end = sorted(np.random.choice(range(size), 2, replace=False))
            # 复制交叉区间
            child1[start : end + 1] = parent1[start : end + 1]
            child2[start : end + 1] = parent2[start : end + 1]
            # 填补交叉区间外的部分
            def fill_child(child, parent, start, end):
                idx = (end + 1) % size
                for gene in parent:
                    if gene not in child:
                        child[idx] = gene
                        idx = (idx + 1) % size

            fill_child(child1, parent2, start, end)
            fill_child(child2, parent1, start, end)

            return child1, child2
        
        return ox(parent1, parent2) # 返回第一个子代
        

    def mutation(self, individual):
        """
        突变操作：采用交换突变
          - 根据突变概率, 随机交换个体中两个城市的位置.
        """
        if np.random.rand() < self.mutation_rate:
            idx1, idx2 = np.random.choice(len(individual), 2, replace=False)
            individual[idx1], individual[idx2] = individual[idx2], individual[idx1]
        return individual

    def iterate(self):
        """
        迭代求解方法：
          - 输入为迭代轮数 num_iterations
          - 基于当前种群进行迭代, 每一轮执行选择、交叉和突变操作.
          - 返回迭代后种群中较优的解, 格式为城市编号排列.
            例如, [1,3,4,5,2] 表示最佳路径 1->3->4->5->2->1.
        """
        num_iterations = self.num_iterations
        self.best_solution = None
        self.best_dist = np.inf
        # for _ in range(num_iterations):
        for _ in tqdm(range(num_iterations), position=0, leave=True):
            # 选择操作
            new_population = self.selection()
            
            # 交叉操作：两两配对生成子代
            # # TODO
            length = len(new_population)
            for i in range(0, length, 2):
                parent1 = new_population[i]
                parent2 = new_population[(i + 1) % length]
                child1, child2 = self.reproduce(parent1, parent2)
                new_population.append(child1)
                new_population.append(child2)
                
            
            # 突变操作
            new_population = [self.mutation(ind) for ind in new_population]
            self.population = new_population

            # 更新记录最优解
            

        cprint("[INFO] Iteration complete.", "blue")

    def get_best_solution(self):
        """
        获取当前种群中最优解.
        返回值:
          - 最优路径 (城市编号排列)
        """
        if self.best_solution is None:
            raise ValueError("No solution found. Please run iterate() first.")
        # 转换为普通 Python 列表和浮点数
        return (self.best_solution.tolist(), float(self.best_dist))

    def plot_progress(self, save_path=None):
        """
        绘制最佳路径和适应度变化
        """
        if not hasattr(self, "best_solution") or self.best_solution is None:
            raise ValueError("No solution found. Please run iterate() first.")

        # 绘制适应度变化
        plt.figure(figsize=(14, 6))

        plt.subplot(1, 2, 1)
        plt.plot(self.record, label="Best Distance")
        plt.title("Optimal Distance Over Generations")
        plt.xlabel("Generation")
        plt.ylabel("Optimal Distance")
        plt.grid(True)
        plt.legend()

        # 绘制最佳路径
        plt.subplot(1, 2, 2)
        best_route = self.best_solution  # 转换为索引
        plt.scatter(self.cities[:, 0], self.cities[:, 1], c="blue", s=50, label="Cities")

        for i in range(self.n):
            from_city = best_route[i]
            to_city = best_route[(i + 1) % self.n]
            plt.plot(
                [self.cities[from_city - 1, 0], self.cities[to_city - 1, 0]],
                [self.cities[from_city - 1, 1], self.cities[to_city - 1, 1]],
                "r-", alpha=0.1
            )

        plt.scatter(
            self.cities[best_route[0], 0],
            self.cities[best_route[0], 1],
            c="green", s=100, label="Start Point"
        )

        plt.title("Optimal Route")
        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        # if save_path:
        #     plt.savefig(save_path)
        # else:
        #     plt.show()
            
            
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        save_path = f"img/best_route_{timestamp}.png"
        plt.savefig(save_path)
        # cprint("[INFO] Plot saved to:", save_path if save_path else "displayed")
        # plt.close()
        cprint(f"[INFO] Plot saved to: {save_path}", "green")
        

# 示例使用:
if __name__ == "__main__":
    # 请确保在当前路径下存在对应的 TSP 数据文件，如 "dj38.tsp"
    ga_tsp = GeneticAlgTSP(cfg_wi)
    # ga_tsp.iterate(1000)

    best_solution, best_fitness = ga_tsp.get_best_solution()

    cprint(f"[INFO] Best solution:", "green")

    for i in best_solution:
        print(i, end="->")
        
    print(best_solution[0])  # 回到起点
    cprint(f"[INFO] Best fitness: {best_fitness}", "green")
    
    ga_tsp.plot_progress()