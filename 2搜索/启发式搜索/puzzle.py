import copy
class Puzzle:
    """初始化一个puzzle"""

    def __init__(self, lst):
        self.board = lst
        self.len = len(lst)
        self.path = []
        self.steps = 0
        self.str = self.board2str()
        self.zero_x, self.zero_y = self.find_zero()

    """打印puzzle"""

    def print(self) -> None:
        for row in self.board:
            for col in row:
                print(f"{col:<2}", end=" ")
            print()

    """视角是0的位置, 0的上下左右移动"""

    def move(self, direction) -> None:
        i_zero, j_zero = self.zero_x, self.zero_y
        if direction == "u" and i_zero > 0:
            self.board[i_zero][j_zero], self.board[i_zero - 1][j_zero] = (
                self.board[i_zero - 1][j_zero],
                self.board[i_zero][j_zero],
            )
            self.steps += 1
            self.zero_y -= 1
            self.path.append("u")
        elif direction == "d" and i_zero < self.len - 1:
            self.board[i_zero][j_zero], self.board[i_zero + 1][j_zero] = (
                self.board[i_zero + 1][j_zero],
                self.board[i_zero][j_zero],
            )
            self.steps += 1
            self.zero_y += 1
            self.path.append("d")
        elif direction == "l" and j_zero > 0:
            self.board[i_zero][j_zero], self.board[i_zero][j_zero - 1] = (
                self.board[i_zero][j_zero - 1],
                self.board[i_zero][j_zero],
            )
            self.steps += 1
            self.zero_x -= 1
            self.path.append("l")
        elif direction == "r" and j_zero < self.len - 1:
            self.board[i_zero][j_zero], self.board[i_zero][j_zero + 1] = (
                self.board[i_zero][j_zero + 1],
                self.board[i_zero][j_zero],
            )
            self.steps += 1
            self.zero_x += 1
            self.path.append("r")
        else:
            return
            
        self.str = self.board2str()

    """找到0的位置"""

    def find_zero(self) -> tuple:
        for i in range(self.len):
            for j in range(self.len):
                if self.board[i][j] == 0:
                    return (i, j)
        return None

    """判断是否puzzle已经完成"""

    def is_solved(self) -> bool:
        return self.str == "1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 0 "


    """计算曼哈顿距离"""

    def h_manhattan(self) -> int:
        distance = 0
        for i in range(self.len):
            for j in range(self.len):
                if self.board[i][j] == 0:
                    continue
                distance += abs(i - (self.board[i][j] - 1) // self.len) + abs(
                    j - (self.board[i][j] - 1) % self.len
                )
        return distance

    """计算欧几里得距离"""

    def h_euclidean(self) -> int:
        distance = 0
        for i in range(self.len):
            for j in range(self.len):
                if self.board[i][j] == 0:
                    continue
                distance += (i - (self.board[i][j] - 1) // self.len) ** 2 + (
                    j - (self.board[i][j] - 1) % self.len
                ) ** 2
        return distance
    
    """计算错位数（在同一行或者同一列，但是顺序颠倒）"""
    def conflict(self) -> int:
        conflict = 0
        for i in range(self.len):
            # 检查行冲突
            max_in_row = -1
            for j in range(self.len):
                value = self.board[i][j]
                if value != 0 and (value - 1) // self.len == i:
                    if value > max_in_row:
                        max_in_row = value
                    else:
                        conflict += 2
            # 检查列冲突
            max_in_col = -1
            for j in range(self.len):
                value = self.board[j][i]
                if value != 0 and (value - 1) % self.len == i:
                    if value > max_in_col:
                        max_in_col = value
                    else:
                        conflict += 2
        return conflict

    def board2str(self) -> str:
        res = ""
        for row in self.board:
            for col in row:
                res += str(col) + " "
        return res
    
    def h_linear_conflict(self) -> int:
        return self.conflict()
    
    def h_custom(self) -> int:
        pass

    """定义 h 和 f 函数作为通用调用接口"""

    def h_fun(self) -> int:
        # return self.h_manhattan()
        # return self.h_euclidean()
        # return self.h_linear_conflict() + self.h_manhattan()
        return self.h_linear_conflict() + self.h_euclidean()
        
    def f_fun(self) -> int:
        # return self.h_fun() + self.steps
        return self.h_fun() + self.steps

    """深拷贝"""
    
    def __deepcopy__(self, memo):
        # print("调用 __deepcopy__")
        new_board = copy.deepcopy(self.board, memo)  # 深拷贝状态
        new_path = self.path[:]  # 复制路径
        new_obj = Puzzle(new_board)  # 创建新对象
        new_obj.path = new_path
        new_obj.steps = self.steps
        new_obj.len = self.len
        memo[id(self)] = new_obj  # 存入 memo，避免递归拷贝问题
        return new_obj

    """定义 < 运算符，让 heapq 能够比较"""

    def __lt__(self, other):
        return self.h_manhattan() < other.h_manhattan()