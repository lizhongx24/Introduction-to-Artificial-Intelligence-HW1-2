"""第 1 题：监督学习。"""

import math


def build_supervised(b):
    r, f = b.rng, b.field
    a = [r.randint(12, 16) / 100 for _ in range(3)]
    c = [r.randint(20, 24) / 100 for _ in range(3)]
    if r.choice([True, False]):
        a, c = c, a
    s = b.section(
        "slA",
        "1A 评估与模型选择",
        5,
        "",
        "下表给出两个模型的三折验证错误率，越小越好；用算术平均选择模型。另考虑含 N 个样本的数据集上的 K 折验证（每折从头训练一次）。",
        {
            "headers": ["候选模型", "三折验证错误率", "说明"],
            "rows": [
                ["模型 M 三折错误率", ", ".join(map(str, a)), ""],
                ["模型 N 三折错误率", ", ".join(map(str, c)), ""],
            ],
        },
    )
    f(s, "cv_cost", "固定一个模型和一组超参数，K 折验证需要训练几次？", "K", 1,
      "每一折轮流作为验证集，其余折用于训练；统计需要独立训练的次数。",
      [("K", "K 次"), ("one", "1 次"), ("N", "总是 N 次，与 K 无关")])
    f(s, "loocv", "关于留一法 LOOCV，哪项正确？", "cost", 1,
      "留一法取 K=N；每次留一个样本验证，其余用于训练。它并不保证模型选择最稳定。",
      [("cost", "每次用 N−1 个样本训练，共训练 N 次；大数据时成本较高"),
       ("stable", "每次只训练一个样本，因此最快且保证最稳定"),
       ("test", "直接在测试集上做留一验证，可避免训练")])
    f(
        s,
        "cvM",
        "模型 M 平均验证错误率",
        sum(a) / 3,
        0.5,
        "对三个验证错误率取算术平均。",
    )
    f(
        s,
        "cvN",
        "模型 N 平均验证错误率",
        sum(c) / 3,
        0.5,
        "对三个验证错误率取算术平均。",
    )
    f(
        s,
        "model",
        "应选择哪个模型？",
        "M" if sum(a) < sum(c) else "N",
        1,
        "比较两模型的三折平均验证错误率，选择较小者。",
        [("M", "模型 M"), ("N", "模型 N")],
    )
    f(
        s,
        "reason",
        "测试集的正确用途",
        "final",
        1,
        "测试集用于模型和超参数确定后的最终评估，不参与训练或调参。",
        [
            ("final", "固定模型与超参数后，作最终评估"),
            ("tune", "反复比较测试误差以调学习率"),
            ("fit", "并入训练集以获得更低测试误差"),
        ],
    )
    xs = [1, r.choice([2, 3])]
    ys = [r.randint(2, 4), r.randint(5, 7)]
    bias, w = r.choice([0.5, 1.0]), r.choice([0.5, 1.5])
    eta = 0.1
    lam = r.choice([0.5, 1.0])
    pred = [bias + w * x for x in xs]
    residual = [v - y for v, y in zip(pred, ys)]
    gb = sum(residual) / 2
    gw = sum(e * x for e, x in zip(residual, xs)) / 2
    s = b.section(
        "slB",
        "1B 线性回归与一次梯度更新",
        10,
        "",
        f"ŷ=b+w·x，初值 (b,w)=({bias},{w})，η={eta}。L=(1/(2m))Σ(ŷ−y)²，m=2。正则版 J=L+(λ/2)w²，λ={lam}；不正则化 b。无正则和有正则两次更新都从上述同一初值出发，不连续更新。",
        {
            "headers": ["样本", "x", "y"],
            "rows": [[i + 1, x, y] for i, (x, y) in enumerate(zip(xs, ys))],
        },
        {"kind": "regression", "x": xs, "y": ys, "initial": [bias, w]},
    )
    s["display_data"] = dict(bias=bias, w=w, eta=eta, lam=lam)
    for i, v in enumerate(pred):
        f(s, f"pred{i}", f"样本 {i+1} 的预测 ŷ", v, 0.5, "代入当前的 b 和 w。")
    f(
        s,
        "loss",
        "平方损失 L",
        sum(e * e for e in residual) / 4,
        1,
        "按题设计算 L = Σ(ŷ−y)²/(2m)，本题 m=2。",
    )
    hints = {
        "gb": "∂L/∂b = Σ(ŷᵢ−yᵢ)/m，即各样本残差的平均值。",
        "gw": "∂L/∂w = Σ[(ŷᵢ−yᵢ)xᵢ]/m，即残差乘对应输入后求平均。",
        "bnew": "从题设初值计算 b′=b−η∂L/∂b，梯度下降使用减号。",
        "wnew": "从题设初值计算 w′=w−η∂L/∂w，梯度下降使用减号。",
        "rgb": "本题不正则化偏置，∂J/∂b=∂L/∂b。",
        "rgw": "在题设初值处计算 ∂J/∂w=∂L/∂w+λw，即对 w 的梯度增加 λw。",
        "rbnew": "从题设初值计算 b′=b−η∂J/∂b；不接着无正则更新后的结果计算。",
        "rwnew": "从题设初值计算 w′=w−η(∂L/∂w+λw)，式中的 w 取初值。",
    }
    for key, label, val in [
        ("gb", "∂L/∂b", gb),
        ("gw", "∂L/∂w", gw),
        ("bnew", "无正则 b′", bias - eta * gb),
        ("wnew", "无正则 w′", w - eta * gw),
        ("rgw", "∂J/∂w", gw + lam * w),
        ("rwnew", "有正则 w′", w - eta * (gw + lam * w)),
    ]:
        f(s, key, label, val, 1, hints[key])
    f(s, "l1_geometry", "二维权重空间中，L1 约束更容易产生稀疏解的几何原因是？", "corners", 1,
      "比较 L1 约束边界的轴上尖角和 L2 约束的光滑边界；稀疏指部分权重恰为 0。",
      [("corners", "L1 约束有位于坐标轴的尖角，更容易使最优解的部分权重为 0"),
       ("smooth", "L1 球比 L2 球光滑，因此所有权重一定为 0"),
       ("same", "L1 与 L2 约束形状相同，只是名称不同")])
    f(s, "regularizer", "许多特征可能无关，希望得到稀疏权重，优先考虑？", "l1", 1,
      "L1 常用于稀疏化；L2 通常使权重整体收缩，不保证精确置零。",
      [("l1", "L1：鼓励部分权重为 0，但不保证恢复所有真实相关特征"),
       ("l2", "L2：保证自动删去所有无关特征"),
       ("none", "不正则化：一定能得到最稀疏的模型")])
    x = r.choice([2, 3])
    coeff = [1, r.choice([-1, 1]), 0.5]
    va = [0.18, 0.12, 0.30]
    tr = [0.20, 0.08, 0.01]
    if r.choice([True, False]):
        va[0], va[1] = va[1], va[0]
    s = b.section(
        "slC",
        "1C 基函数与泛化",
        5,
        "",
        f"给定 φ(x)=(1,x,x²)，x={x}，系数 θ={coeff}，预测为 θᵀφ(x)。下表三个候选模型在同一训练/验证划分上评估；按验证误差选模型。",
        {
            "headers": ["候选模型", "训练误差", "验证误差"],
            "rows": [
                [f"{n}（{d}阶）", t, v] for n, d, t, v in zip("ABC", [1, 3, 5], tr, va)
            ],
        },
    )
    s["display_data"] = dict(x=x, coeff=coeff)
    f(s, "phi2", "φ 的第三个分量", x * x, 1, "基函数第三项为 x²。")
    f(
        s,
        "prediction",
        "给定 θ 的预测",
        coeff[0] + coeff[1] * x + coeff[2] * x * x,
        1,
        "对三个特征分别乘对应系数后求和。",
    )
    f(
        s,
        "select",
        "选择哪个候选模型？",
        "A" if va[0] < va[1] else "B",
        1,
        "只按验证误差比较。",
        [(k, f"模型 {k}") for k in "ABC"],
    )
    f(
        s,
        "overfit",
        "训练误差最低、验证误差却最高的模型",
        "C",
        1,
        "分别找出训练误差最小和验证误差最大的模型，再核对是否为同一模型。",
        [(k, f"模型 {k}") for k in "ABC"],
    )
    f(
        s,
        "evidence",
        "表格支持哪种解释？",
        "gap",
        1,
        "训练误差不是未见数据误差的保证。",
        [
            ("gap", "复杂模型可拟合训练集，但未必泛化更好"),
            ("train", "只要训练误差下降，验证误差一定下降"),
            ("test", "应查看测试集并反复调整模型阶数"),
        ],
    )
    k = r.choice([2, 3, 4])
    target = r.randrange(3)
    p = [k / (k + 2), 1 / (k + 2), 1 / (k + 2)]
    logits = [math.log(k), 0, 0]
    eta = 0.2
    s = b.section(
        "slD",
        "1D Softmax 与交叉熵",
        5,
        "",
        f"三类 logits 为 (ln {k},0,0)，正确类别为 {target+1}（one-hot 标签）。pⱼ=exp(aⱼ)/Σexp(aₖ)，单样本 L=−ln pᵧ。给定 ∂L/∂aⱼ=pⱼ−yⱼ，以 η={eta} 直接对 logits 做一步梯度下降。这里没有正则项。",
    )
    s["display_data"] = dict(k=k, target=target+1, eta=eta)
    for i, prob in enumerate(p):
        f(s, f"p{i}", f"类别 {i+1} 的概率", prob, 0.5, "先计算指数并归一化。")
    f(s, "ce", "交叉熵 L", -math.log(p[target]), 1.5, "使用正确类别概率的负自然对数。")
    f(
        s,
        "a0new",
        "更新后第 1 个 logit",
        logits[0] - eta * (p[0] - int(target == 0)),
        1,
        "用旧概率计算梯度；a′=a−η(p−y)。",
    )
    f(
        s,
        "direction",
        "本次更新后，正确类别概率如何变化？",
        "up",
        1,
        "检查正确类别和其他类别 logits 的相对变化。",
        [("up", "增大"), ("down", "减小"), ("same", "不变")],
    )
