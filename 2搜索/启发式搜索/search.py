from puzzle import Puzzle
import heapq
import copy


def A_star(puzzle: Puzzle, pq_len:int = 10000) -> list:
    visited = set()
    pq = []
    heapq.heappush(pq, (puzzle.f_fun(), puzzle))
    
    pq_len_ = int(pq_len * 3 / 2)

    while pq:
        # 剪枝优化
        if len(pq) > pq_len:
            pq = heapq.nsmallest(pq_len_, pq)
        _, now = heapq.heappop(pq)
        if now.is_solved():
            return now.path
        visited.add(now.str)
        for direction in ["u", "d", "l", "r"]:
            new_puzzle = copy.deepcopy(now)
            new_puzzle.move(direction)
            if new_puzzle.str not in visited:
                heapq.heappush(pq, (new_puzzle.f_fun(), new_puzzle))


"""
初始化：
计算初始阈值 f(S) = g(S) + h(S)，其中 g(S) = 0（起点代价），h(S) 为曼哈顿距离。
进行深度受限的DFS：

执行迭代加深的DFS：
在每次搜索中，扩展当前状态 n 并计算其 f(n) = g(n) + h(n)。
若 f(n) > 当前阈值，则剪枝，并记录新的 >>最小<< 超出阈值的 f(n) 作为下一次迭代的新阈值。

若找到目标状态，则返回路径。
增加阈值并重复：

使用上次迭代中的最小超出值作为新的阈值。
重新进行DFS搜索，直到找到目标或确定无解。
"""


def IDA_star(puzzle: Puzzle) -> list:
    # f     = g +  h
    f_bound = 0 + puzzle.h_fun()
    while True:
        visited = set()
        new_f, res = dfs(puzzle, 0, f_bound, visited)
        
        if new_f == -1:
            return res
        if new_f == float('inf'):
            return None
  
        f_bound = new_f
        # print(f"new f bound: {f_bound}")


def dfs(puzzle: Puzzle, g: int, f_bound: int, visited: set) -> tuple:
    visited.add(puzzle.str)
    f = g + puzzle.h_fun()
    if f > f_bound:
        return (f, None)
    if puzzle.is_solved():
        return (-1, puzzle.path)

    min_f_over_bound = float("inf")

    pq = []
    # heapq.heappush(pq, (puzzle.f_fun(), puzzle))
    
    for dir in ["u", "d", "l", "r"]:
        new_puzzle = copy.deepcopy(puzzle)
        new_puzzle.move(dir)
        if new_puzzle.str not in visited:
            heapq.heappush(pq, (new_puzzle.f_fun(), new_puzzle))
        
    while pq:
        _, best_step = heapq.heappop(pq)
        new_f, res = dfs(best_step, g + 1, f_bound, visited)
        
        if new_f == -1:
            return (-1, res)
        
        min_f_over_bound = min(new_f, min_f_over_bound)
        
    visited.remove(puzzle.str)  # 回溯：移除当前状态
    return (min_f_over_bound, None)