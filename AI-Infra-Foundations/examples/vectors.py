"""Run python vectors.py 1. Add --check for automatic verification."""
import sys
import torch

lessons = [
  [
    "向量是什么",
    "x = torch.tensor([2, 4, 6, 8])",
    "x.shape|向量的形状",
    "x.ndim|有几个轴",
    "x.numel()|共有几个数",
    "x.dtype|元素是什么类型",
    "x.float()|把整数向量转为浮点向量"
  ],
  [
    "取出想要的数",
    "x = torch.tensor([2, 4, 6, 8])",
    "x[0]|取第一个数",
    "x[-1]|取最后一个数",
    "x[1:3]|取中间两个数",
    "x[::2]|从第一个数开始隔一个取一个",
    "x[x > 4]|仅保留大于 4 的元素"
  ],
  [
    "向量运算",
    "x = torch.tensor([1., 2., 3.]); y = torch.tensor([4., 5., 6.])",
    "x + 2|每个数加 2",
    "x * y|对应位置相乘",
    "x @ y|求点积",
    "x.sum()|求和",
    "x.mean()|求平均数",
    "torch.linalg.vector_norm(x)|求欧氏长度"
  ],
  [
    "从向量变成矩阵",
    "a = torch.arange(1, 7).reshape(2, 3)",
    "a[1, 2]|取第二行第三列",
    "a[:, 1]|第二列，一维",
    "a[:, 1:2]|第二列，保留二维",
    "a.sum(dim=0)|把两行相加",
    "a.sum(dim=1)|每一行单独求和",
    "a.T|交换行列"
  ],
  [
    "调整形状",
    "x = torch.tensor([3., 4., 5.])",
    "x.unsqueeze(0)|构造一行三列",
    "x.unsqueeze(1)|构造三行一列",
    "x.unsqueeze(0).squeeze(0)|只去掉刚加的第 0 维",
    "torch.stack([x,x])|沿新轴堆成两行",
    "torch.cat([x,x])|沿原轴接成六个数"
  ],
  [
    "广播和矩阵乘法",
    "a = torch.arange(1.,7.).reshape(2,3); x = torch.tensor([1.,2.,3.])",
    "a + x|每一行加同一个向量",
    "a * x|各列分别乘 1、2、3",
    "a @ x|每行和 x 做点积",
    "a @ x[:,None]|同上但结果保留列维度",
    "a - a.mean(1,keepdim=True)|每行减本行均值",
    "a @ a.T|两行之间两两做点积"
  ],
  [
    "第一次小作品",
    "scores = torch.tensor([[70.,80.,90.],[50.,60.,70.],[90.,90.,90.]]); weights = torch.tensor([0.2,0.3,0.5])",
    "scores.mean(0)|三科各自平均分",
    "scores.mean(1)|每人平均分",
    "scores @ weights|三人加权总分",
    "(scores @ weights).argmax()|最高分所在行的下标",
    "scores[(scores @ weights)>=80]|取出加权分至少 80 的人的完整成绩"
  ]
]

def lesson(row, demo):
    title, setup, *tasks = row
    print("\n", title, "\n", setup)
    # Only the fixed expressions above are executed. Learner input is never evaluated.
    env = {"torch": torch}
    exec(setup, env)
    for name in sorted(set(env) - {"torch", "__builtins__"}):
        print(name, "=", env[name])
    for task in tasks:
        expr, prompt = task.split("|", 1)
        print("\n", prompt)
        if not demo:
            input("先在纸上或另一个 Python 窗口写出表达式、形状和结果。回车看答案 ")
        result = eval(expr, env)
        print(expr, "=>", result)
        if isinstance(result, torch.Tensor):
            print("shape", tuple(result.shape), "dtype", result.dtype)
    return result

if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "1"
    if arg == "--check":
        for row in lessons:
            result = lesson(row, True)
        torch.testing.assert_close(result, torch.tensor([[70.,80.,90.],[90.,90.,90.]]))
        print("PASS", sum(len(row)-2 for row in lessons), "expressions")
    elif arg.isdigit() and 1 <= int(arg) <= len(lessons):
        lesson(lessons[int(arg)-1], False)
    else:
        raise SystemExit("Use a lesson number 1-7 or --check")
