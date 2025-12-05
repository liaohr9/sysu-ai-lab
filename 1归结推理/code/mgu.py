from typing import Tuple, Dict
import re

# 调用 `MGU('P(xx,a)', 'P(b,yy)')`后返回字典 `{'xx':'b', 'yy':'a'}`.

# 调用 `MGU('P(a,xx,f(g(yy)))', 'P(zz,f(zz),f(uu))')`后返回字典 `{'zz':'a', 'xx':'f(a)', 'uu':'g(yy)'}`.

"""
递归：
    递归基
        两个常量
            一样：返回空字典
            不一样：返回False
        一个常量，一个变量
            返回{变量：常量}
        两个变量
            一样：返回空字典
            不一样：返回{变量1：变量2}
        一个变量，一个函数
            返回{变量：函数}
        一个常量，一个函数
            返回False
    递归体
·       两个函数
            递归调用
"""


"""
区分变量和常量
1。 常量用字母表前面的字母表示，a-q
2。 变量用字母表后面的字母表示，r-z
"""

CONSTANT = 0
VARIABLE = 1
FUNCTION = 2

def extract_vars_consts_predicates(mode="init", word=None):
        if mode == "init":
            expression = str
        else:
            expression = word
        matches = re.findall(r"\b([A-Z][a-zA-Z0-9_]*)\((.*?)\)", expression)

        constants = set()
        variables = set()
        predicates = set()

        for match in matches:
            predicate, args_str = match
            predicates.add(predicate)
            # 分割参数列表，例如 "tony,u" 变成 ["tony", "u"]
            args = args_str.split(",")
            for arg in args:
                # 变量通常是单个字母或较短的符号，而常量是具体名字
                if re.match(r"^[a-z]$", arg):
                    variables.add(arg)
                else:
                    constants.add(arg)
                    
        return list(constants), list(variables), list(predicates)

   
class Mgu:
    def __init__(self, constants:set, variables:set, predicates:set):
    
        self.variables = variables
        self.constants = constants
        self.predicates = predicates        
                
        # correct!
    def get_type(self, x) -> int:
        # 检测有无括号
        if '(' in x:
            # example: 'f(a,b,x)'
            coefs = x[x.index('(')+1:-1].split(',')
            # print(coefs)
            
            for coef in coefs:
                type_coef = self.get_type(coef)
                if type_coef == VARIABLE or type_coef == FUNCTION:
                    return FUNCTION
            return CONSTANT
        elif x in self.constants:
            return CONSTANT
        elif x in self.variables:
            return VARIABLE

    def get_mgu(self, x:str, y:str) -> Tuple[Dict, bool]:
        stk = []
        stk.append((x, y))
        
        res = {}
        
        while stk:
            x, y = stk.pop()
            
            type_x = self.get_type(x)
            type_y = self.get_type(y)
            
            # TODO many old and new
            olds = []
            news = []
            
            if type_x == CONSTANT and type_y == CONSTANT:
                if x == y:
                    continue
                else:
                    return (res, False)
            elif type_x == CONSTANT and type_y == FUNCTION :
                # cx, vx, px = extract_vars_consts_predicates(mode="word", word=x)
                # cy, vy, py = extract_vars_consts_predicates(mode="word",word=y)
                _idx = y.index('(')
                idx_ = y.index(')')
                if _idx != -1 and idx_ != -1:
                    py = y[:_idx]
                    vy = y[_idx+1:idx_].split(',')
                _idx = x.index('(')
                idx_ = x.index(')')
                if _idx != -1 and idx_ != -1:
                    px = x[:_idx]
                    cx = x[_idx+1:idx_].split(',')
                if px == py or '~'+px == py or px == '~'+py:
                    for i in range(len(vy)):
                        if vy[i] in self.variables:
                            res[vy[i]] = cx[i]
                            # TODO fix
                            olds.append(vy[i])
                            news.append(cx[i])
                        else:
                            if (vy[i] == cx[i]):
                                continue
                            else:
                                return (res, False)
                else:
                    return (res, False)
            elif type_x == FUNCTION and type_y == CONSTANT:
                # cx, vx, px = extract_vars_consts_predicates(mode="word", word=x)
                # cy, vy, py = extract_vars_consts_predicates(mode="word",word=y)
                _idx = y.index('(')
                idx_ = y.index(')')
                if _idx != -1 and idx_ != -1:
                    py = y[:_idx]
                    cy = y[_idx+1:idx_].split(',')
                _idx = x.index('(')
                idx_ = x.index(')')
                if _idx != -1 and idx_ != -1:
                    px = x[:_idx]
                    vx = x[_idx+1:idx_].split(',')
                if px == py or '~'+px == py or px == '~'+py:
                    for i in range(len(vx)):
                        if vx[i] in self.variables:
                            res[vx[i]] = cy[i]
                            # TODO fix
                            olds.append(vx[i])
                            news.append(cy[i])
                        else:
                            if (vx[i] == cy[i]):
                                continue
                            else:
                                return (res, False)
                else:
                    return (res, False)
            elif type_x == CONSTANT and type_y == VARIABLE:
                res[y] = x
                olds.append(y)
                news.append(x)
            elif type_x == VARIABLE and type_y == CONSTANT:
                res[x] = y
                olds.append(x)
                news.append(y)
            elif type_x == VARIABLE and type_y == VARIABLE:
                if x == y:
                    continue
                else:
                    res[x] = y
                    olds.append(x)
                    news.append(y)
            elif type_x == VARIABLE and type_y == FUNCTION:
                # 如果fun中有x，那么会出现环，失败
                if x in y:
                    return (res, False)
                res[x] = y
                olds.append(x)
                news.append(y)
            elif type_x == FUNCTION and type_y == VARIABLE:
                # 如果fun中有y，那么会出现环，失败
                if y in x:
                    return (res, False)
                res[y] = x
                olds.append(y)
                news.append(x)
            elif type_x == FUNCTION and type_y == FUNCTION:
                # 检测函数名是否一样
                if x[:x.index('(')] != y[:y.index('(')]:
                    return (res, False)
                
                # 检测参数个数是否一样
                coefs_x = x[x.index('(')+1:-1].split(',')
                coefs_y = y[y.index('(')+1:-1].split(',')
                
                if len(coefs_x) != len(coefs_y):
                    return (res, False)
                
                for coef_x, coef_y in zip(reversed(coefs_x), reversed(coefs_y)):
                    stk.append((coef_x, coef_y))
                continue
                    
            # 如果执行到这，说明发生了替换，需要更新
            for i in range(len(stk)):
                tmp_x, tmp_y = stk[i]
                have_replace = False
                for i in len(olds):
                    if olds[i] in tmp_x:
                        tmp_x = tmp_x.replace(olds[i], news[i])
                        have_replace = True
                    if olds[i] in tmp_y:
                        tmp_y = tmp_y.replace(olds[i], news[i])
                        have_replace = True
                if have_replace:
                    stk[i] = (tmp_x, tmp_y)
                    
        return (res, True)
            

if __name__ == "__main__":
    # x = 'P(xx,a)'
    # y = 'P(b,yy)'
    # print('-'*30)
    # print("mgu for x = {}, y = {}".format(x, y))
    
    # mgu = Mgu()
    
    # dic, isSuccess = mgu.get_mgu(x, y)
    
    # if isSuccess:
    #     print(dic)
    
    # x = 'P(a,xx,f(g(yy)))'
    # y = 'P(zz,f(zz),f(uu))'
    # print('-'*30)
    # print("mgu for x = {}, y = {}".format(x, y))
    # dic, isSuccess = mgu.get_mgu(x, y)
    # if isSuccess:
    #     print(dic)
    
    # # print(get_type('f(a,b,g(h(a)))'))
    
    pass