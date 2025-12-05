from search import *
import time
import multiprocessing
import yaml

class Tester:
    def __init__(self, search_func):
        self.search_func = search_func
        self.test_cases = [
            [
                [1, 2, 4, 8],
                [5, 7, 11, 10],
                [13, 15, 0, 3],
                [14, 6, 9, 12]
            ],
            [
                [5, 1, 3, 4],
                [2, 7, 8, 12],
                [9, 6, 11, 15],
                [0, 13, 10, 14]
            ],
            [
                [14, 10, 6, 0],
                [4, 9, 1, 8],
                [2, 3, 5, 11],
                [12, 13, 7, 15]
            ],
            [
                [6, 10, 3, 15],
                [14, 8, 7, 11],
                [5, 1, 0, 2],
                [13, 12, 9, 4]
            ],
            [
                [11, 3, 1, 7],
                [4, 6, 8, 2],
                [15, 9, 10, 13],
                [14, 12, 0, 5]
            ],
            [
                [0, 5, 15, 14],
                [7, 9, 6, 13],
                [1, 2, 12, 10],
                [8, 11, 4, 3]
            ]
        ]
        self.recode = {}
        
    def test_one(self, i):
        print(f"Running tests...{i + 1}")
        matrix = self.test_cases[i]
        print(f"Test case {i + 1}:")
        puzzle = Puzzle(matrix)
        time_start = time.time()

        result = self.search_func(copy.deepcopy(puzzle))
        
        time_end = time.time()
        print(f"test {i + 1} Result path:", result)
        print(f"test {i + 1} Total steps:", len(result))
        print(f"test {i + 1} Time cost:", time_end - time_start)
        print(f"-" * 40)
        
        task_name = f"test_{i + 1}"
        task_res = [len(result), time_end - time_start]
        
        return (task_name, task_res)
    

    def test_all(self):
        print("Running tests...")
        with multiprocessing.Manager() as manager:
            recode_dict = manager.dict()  # Shared dictionary for subprocesses
            processes = []
            for i, _ in enumerate(self.test_cases):
                process = multiprocessing.Process(
                    target=self._test_one_with_recode, 
                    args=(i, recode_dict)
                )
                processes.append(process)
                process.start()
                time.sleep(2)

            for process in processes:
                process.join()

            self.recode = dict(recode_dict)  # Copy shared dictionary to the main process

        print("All tests done.")
        print("\033[92mSaving results?\033[0m")
        ans = input("Y/N: ")
        if ans.lower() == "y":
            # Modify results to include "step" and "time" before numbers
            formatted_recode = {
                task: {"step": res[0], "time": res[1]} for task, res in self.recode.items()
            }
            with open("result/res_1_time.yaml", "w", encoding="utf-8") as file:
                yaml.dump(formatted_recode, file)
            print("Results saved.")
        else:
            print("Results not saved.")

    def _test_one_with_recode(self, i, recode_dict):
        task_name, task_res = self.test_one(i)
        recode_dict[task_name] = task_res
        
        
        
    def test_pq_len(self):
        print("Running tests...")
        with multiprocessing.Manager() as manager:
            recode_dict = manager.dict()
            processes = []
            for i, _ in enumerate(self.test_cases):
                process = multiprocessing.Process(
                    target=self._test_pq_len_one, 
                    args=(i, recode_dict)
                )
                processes.append(process)
                process.start()
                time.sleep(0.5)
                
            for process in processes:
                process.join()
                
            self.recode = dict(recode_dict)
        
        # Debugging step: print recorded results
        print("\nDEBUG: self.recode content:")
        print(self.recode)

        print("All tests done.")
        print("\033[92mSaving results?\033[0m")

        # ans = input("Y/N: ")
        ans = "y"
        
        if ans.lower() == "y":
            formatted_recode = {
                task: dict(sorted(
                    {pq_len: {"step": res[pq_len]["step"], "time": res[pq_len]["time"]} for pq_len in res}.items()
                )) for task, res in self.recode.items()
            }
            with open("result/pq_len_man_lin_without_step.yaml", "w", encoding="utf-8") as file:
                yaml.dump(formatted_recode, file)
            print("Results saved.")
        else:
            print("Results not saved.")

    def _test_pq_len_one(self, i, recode_dict):
        print(f"Running tests...{i + 1}")
        matrix = self.test_cases[i]
        print(f"Test case {i + 1}:")
        puzzle = Puzzle(matrix)
        time_start = time.time()
        pq_lens = [100, 500, 1000, 2000, 4000, 8000, 10000, 20000, 50000]
        task_name = f"test_{i + 1}"
        task_res = {}

        for pq_len in pq_lens:
            print(f"Testing with pq_len = {pq_len}")
            result = self.search_func(copy.deepcopy(puzzle), pq_len=pq_len)
            time_end = time.time()
            print(f"test {i + 1} (pq_len={pq_len}) Result path:", result)
            print(f"test {i + 1} (pq_len={pq_len}) Total steps:", len(result))
            print(f"test {i + 1} (pq_len={pq_len}) Time cost:", time_end - time_start)
            print(f"-" * 40)

            task_res[pq_len] = {"step": len(result), "time": time_end - time_start}

        recode_dict[task_name] = task_res

if __name__ == "__main__":
    # tester = Tester(search_func = A_star)
    # tester.test_all()
    tester = Tester(search_func = IDA_star)
    tester.test_all()