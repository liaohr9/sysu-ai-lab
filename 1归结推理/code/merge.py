import re
from mgu import Mgu

mgu = None
sen_list = []

isDebug = False

"""
知识库
    包含若干句子
    以字典形式存储句子 {序号 -> 句子}
"""


class KnowledgeBase:
    def __init__(self, input_str):
        self.input_str = input_str
        self.sentences = {}
        self.num = 0
        self.constants = set()
        self.variables = set()
        self.predicates = set()

        self.record = []

    def parse(self):
        for sen in self.input_str[1:-1].split("),("):
            constants, variables, predicates = self.add_sentence(sen)
            self.constants.update(constants)
            self.variables.update(variables)
            self.predicates.update(predicates)

        # print(self.sentences)
        for sen in self.sentences:
            if isDebug:
                print(sen, end=": ")
                self.sentences[sen].print_sentence()
            sen_list.append(
                Statement("O", num=sen, content=self.sentences[sen].toStr())
            )

        self.num_origin = self.num

        return self.constants, self.variables, self.predicates

    def add_sentence(self, sen):
        # 如果已经有了这句，不再添加
        if sen in self.sentences.values():
            return
        self.num += 1
        new_sen = Sentence(sen)
        self.sentences[self.num] = new_sen
        return new_sen.extract_vars_consts_predicates()

    def merge_one(self):
        have_merged = False
        this_run_sens = self.sentences.copy()
        for sen1 in this_run_sens:
            for sen2 in this_run_sens:
                if (
                    sen1 != sen2
                    and (sen1, sen2) not in self.record
                    and (sen2, sen1) not in self.record
                ):
                    word1, word2, dic = self.sentences[sen1].try_merger(
                        self.sentences[sen2]
                    )
                    if word1 != -1:
                        # 合并两句
                        have_merged = True
                        new_sen = Sentence("")
                        if dic != None:
                            keys = list(dic.keys())

                            for word in self.sentences[sen1].words:
                                if word != word1:
                                    # 如果包含key，替换为value
                                    tmp = self.sentences[sen1].words[word]
                                    for key in keys:
                                        tmp = re.sub(
                                            r"\b{}\b".format(re.escape(key)),
                                            dic[key],
                                            tmp,
                                        )
                                    new_sen.add_word(tmp)
                            for word in self.sentences[sen2].words:
                                if word != word2:
                                    tmp = self.sentences[sen2].words[word]
                                    for key in keys:
                                        tmp = re.sub(
                                            r"\b{}\b".format(re.escape(key)),
                                            dic[key],
                                            tmp,
                                        )
                                    # 如果new_sen中已经有了这个词，不再添加
                                    if tmp not in new_sen.words.values():
                                        new_sen.add_word(tmp)
                        else:
                            for word in self.sentences[sen1].words:
                                if word != word1:
                                    new_sen.add_word(
                                        self.sentences[sen1].words[word]
                                    )
                            for word in self.sentences[sen2].words:
                                if word != word2:
                                    new_sen.add_word(
                                        self.sentences[sen2].words[word]
                                    )

                        # 记录已经合并过的句子对
                        self.record.append((sen1, sen2))
                        self.record.append((sen2, sen1))
                        word1 = (
                            chr(ord("a") + word1 - 1)
                            if self.sentences[sen1].num != 1
                            else ""
                        )
                        word2 = (
                            chr(ord("a") + word2 - 1)
                            if self.sentences[sen2].num != 1
                            else ""
                        )

                        # 检查新句子是否已经存在
                        if any(
                            new_sen.words == sentence.words
                            for sentence in self.sentences.values()
                        ):
                            continue

                        self.num += 1
                        if isDebug:
                            print(self.num, end=": ")

                            print(
                                "R[", sen1, word1, ",", sen2, word2, "]", sep="", end=""
                            )

                            if dic != None:
                                keys = list(dic.keys())
                                values = list(dic.values())
                                print(
                                    {key: value for key, value in dic.items()}, end=""
                                )
                                print("{", end="")
                                for i in range(len(keys)):
                                    if i == len(keys) - 1:
                                        print(keys[i], "=", values[i], end="}")
                                    else:
                                        print(keys[i], "=", values[i], end="; ")

                        self.sentences[self.num] = new_sen
                        if isDebug:
                            print(" = ", end="")
                            new_sen.print_sentence()

                        sen_list.append(
                            Statement(
                                "R",
                                num=self.num,
                                sen1=sen1,
                                word1=word1,
                                sen2=sen2,
                                word2=word2,
                                content=new_sen.toStr(),
                                dic=dic,
                            )
                        )
                        if new_sen.num == 0:
                            return False
                        continue

        return have_merged


"""
句子
    包含若干词
    以字典形式存储词 {序号 -> 词}
"""


class Sentence:
    def __init__(self, input_str):
        self.words = {}
        # self._set = set()
        self.str = input_str
        self.num = 0
        # self.usable = True
        if input_str == "":
            return
        # for word in input_str.split(','):
        #     self.num += 1
        #     self.words[self.num] = word
        # 按照),分割但是不包括)
        for word in re.split(r",(?![^(]*\))", input_str):
            self.num += 1
            self.words[self.num] = word

    def try_merger(self, sen):
        for word1 in self.words:
            for word2 in sen.words:
                if ("~" + self.words[word1] == sen.words[word2]) or (
                    self.words[word1] == "~" + sen.words[word2]
                ):
                    return (word1, word2, None)
                else:
                    p1 = sen.words[word2].split("(")[0]
                    p2 = self.words[word1].split("(")[0]
                    if p1 == "~" + p2 or p2 == "~" + p1:
                        res, isSuccess = mgu.get_mgu(
                            self.words[word1], sen.words[word2]
                        )
                        if isSuccess:
                            return (word1, word2, res)

        return (-1, -1, None)

    def add_word(self, word):
        self.num += 1
        self.words[self.num] = word

    def extract_vars_consts_predicates(self, mode="init", word=None):
        if mode == "init":
            expression = self.str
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

        # 检测如果var里有单个字母，如果在r以前，就是常量，否则是常量
        variables_copy = set(variables)
        for var in variables_copy:
            if len(var) == 1:
                if ord(var) < ord("r"):
                    constants.add(var)
                    variables.remove(var)
        constants_copy = set(constants)
        for cons in constants_copy:
            if len(cons) == 2:
                if ord(cons[0]) > ord("r"):
                    variables.add(cons)
                    constants.remove(cons)

        # print("debug")

        return list(constants), list(variables), list(predicates)

    def print_sentence(self):
        print("(", end="")
        for i in range(1, self.num + 1):
            if i == self.num:
                print(self.words[i], end="")
            else:
                print(self.words[i], end=",")
        print(")")

    def toStr(self) -> str:
        result = "("
        for i in range(1, self.num + 1):
            if i == self.num:
                result += self.words[i]
            else:
                result += self.words[i] + ","
        result += ")"
        return result


"""
推理机
    包含一个知识库和若干方法
"""


class InferenceEngine:
    def __init__(self, input_str):
        # 处理输入字符串
        input_str = input_str.replace(" ", "").replace(",)", ")")
        self.KB_name = input_str.split("=")[0]
        self.KB = KnowledgeBase(input_str.split("=")[1][1:-1])
        (constants, variables, predicates) = self.KB.parse()

        global mgu

        # if len(constants) == 0:
        #     variables = list(constants)
        #     constants.clear()

        mgu = Mgu(constants, variables, predicates)

    def print_KB(self):
        for i in range(1, self.KB.num + 1):
            print(self.KB.sentences[i].words)

    def merge_all(self):
        while self.KB.merge_one():
            continue

        if self.KB.sentences[self.KB.num].num == 0:
            print("--------------------successed---------------------")
        else:
            print("----------------------failed----------------------")
            sen_list.clear()
            return

        # simplify the output
        # print('--------------------simplified--------------------')
        sim_set = set()
        sim_dic = {}
        for i in range(1, self.KB.num_origin + 1):
            sim_set.add(i)
        queue = []
        stack = []
        # initialize the queue
        queue.append(self.KB.num)
        while len(queue) != 0:
            cur = queue.pop(0)
            stack.append(cur)
            sim_set.add(self.KB.num)
            # TODO
            mode, num, sen1, word1, sen2, word2, content, dic = sen_list[
                cur - 1
            ].getInfo()
            if mode == "R":
                if sen2 not in sim_set:
                    queue.append(sen2)
                if sen1 not in sim_set:
                    queue.append(sen1)
            elif mode == "O":
                pass
        for i in range(self.KB.num_origin, 0, -1):
            stack.append(i)

        # print("debug")
        cnt = 1
        stack_copy = stack.copy()
        stack_len = len(stack)
        while len(stack) != 0:
            cur = stack.pop()
            print(cnt, end=": ")
            cnt += 1
            mode, num, sen1, word1, sen2, word2, content, dic = sen_list[
                cur - 1
            ].getInfo()
            if mode == "R":
                sen1 = stack_len - stack_copy.index(sen1)
                sen2 = stack_len - stack_copy.index(sen2)
                print("R[", sen1, word1, ",", sen2, word2, "]", sep="", end="")
                if dic != None:
                    keys = list(dic.keys())
                    values = list(dic.values())
                    print("{", end="")
                    for i in range(len(keys)):
                        if i == len(keys) - 1:
                            print(keys[i], "=", values[i], end="}")
                        else:
                            print(keys[i], "=", values[i], end="; ")
                print(" = ", end="")
                print(content)
            elif mode == "O":
                print(content)

        print("------------------------end------------------------\n\n")
        sen_list.clear()
        global mgu
        mgu = None


class Statement:
    def __init__(
        self,
        mode: str,
        num: int,
        sen1: int = None,
        word1: str = None,
        sen2: int = None,
        word2: str = None,
        content: str = None,
        dic: dict = None,
    ):
        self.mode = mode
        self.num = num
        self.sen1 = sen1
        self.word1 = word1
        self.sen2 = sen2
        self.word2 = word2
        self.content = content
        self.dic = dic

    def print(self):
        if self.mode == "R":
            print(
                "R[",
            )
            pass
        elif self.mode == "O":
            pass

    def getInfo(self):
        return (
            self.mode,
            self.num,
            self.sen1,
            self.word1,
            self.sen2,
            self.word2,
            self.content,
            self.dic,
        )


if __name__ == "__main__":
    # ie = InferenceEngine('KB = {(A(tony),),(A(mike),),(A(john),),(L(tony,rain),),(L(tony,snow),),(~A(x),S(x),C(x)),(~C(y),~L(y,rain)),(L(z,snow),~S(z)),(~L(tony,u),~L(mike,u)),(L(tony,v),L(mike,v)),(~A(w),~C(w),S(w))}')
    # ie.merger_all()

    # # print('\n-----------------')

    # # ie = InferenceEngine("KB = {(O(tony,mike),),(O(mike,john),),(G(tony),),(~G(john),),(~O(x,y),~G(x),G(y))}")
    # ie = InferenceEngine("KB = {(On(tony,mike),),(On(mike,john),),(Green(tony),),(~Green(john),),(~On(xx,yy),~Green(xx),Green(yy))}")
    # ie.merger_all()
    pass
