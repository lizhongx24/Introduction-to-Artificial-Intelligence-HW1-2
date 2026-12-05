"""第 2 题：回报、价值学习与策略梯度。"""


def build_reinforcement(b):
    r, f = b.rng, b.field
    gamma = r.choice([0.8, 0.9])
    alpha = 0.2
    ra = r.choice([1, 2])
    rb = r.choice([2, 3, 4])
    rac = 0
    rat = -1
    rc = 2
    # Each historical return follows a complete path allowed by this MDP.
    from fractions import Fraction
    from itertools import product
    g = Fraction(str(gamma))
    possible_returns = [ra + g * rb, ra + g * (rb - 2), 2 * g, Fraction(-1)]
    # Select three realizable returns whose mean has at most two decimal places.
    histories = [xs for xs in product(possible_returns, repeat=3)
                 if (sum(xs) * 100 / 3).denominator == 1]
    history = r.choice(histories)
    va = float(sum(history) / 3)
    vb = r.choice([0.0, 1.0])
    vc = r.choice([1.0, 3.0])
    pi = 0.5
    ga = ra + gamma * rb
    table = {
        "headers": ["状态 / 动作", "下一状态（概率）", "即时奖励"],
        "rows": [
            ["A / 左", "B (1)", ra],
            ["A / 右", "C (0.5)；T (0.5)", "0；−1"],
            ["B / 结束", "T (1)", rb],
            ["B / 另一动作", "T (1)", rb - 2],
            ["C / 结束", "T (1)", rc],
        ],
    }
    common = f"γ={gamma}，学习率 α={alpha}。T 为终止状态，V(T)=0。固定策略在 A、B 的两个动作间均匀选择。旧 V(A)={va}，V(B)={vb}，V(C)={vc}。观测完整轨迹：A —左 / r₁={ra}→ B —结束 / r₂={rb}→ T。以下各方法都从给定旧表独立更新，不互相覆盖。Gₜ=Σₖ γᵏ rₜ₊ₖ₊₁。"
    s = b.section(
        "rlA",
        "2A 回报与 Bellman 期望",
        6,
        "",
        common,
        table,
        {
            "kind": "mdp",
            "trajectory": ["A", "B", "T"],
            "rewards": [ra, rb],
            "gamma": gamma,
        },
    )
    f(
        s,
        "G0",
        "轨迹在 t=0（A）的回报 G₀",
        ga,
        1.5,
        "从 r₁ 开始，只有后面的奖励乘一次 γ。",
    )
    f(
        s,
        "G1",
        "轨迹在 t=1（B）的回报 G₁",
        rb,
        1.5,
        "这是终止前最后一步，没有额外折扣。",
    )
    target = pi * (ra + gamma * vb) + (1 - pi) * (0.5 * (rac + gamma * vc) + 0.5 * rat)
    f(
        s,
        "bellman",
        "用固定策略及旧 V 表对 A 做一次 Bellman 期望备份",
        target,
        2,
        "同时对策略选动作概率和环境转移概率求期望。",
    )
    f(
        s,
        "source",
        "为什么一次观测回报不必等于这次 Bellman 备份？",
        "sample",
        1,
        "区分一条采样轨迹与基于旧估计的条件期望。",
        [
            ("sample", "一个来自完整采样回报，另一个对动作/转移求期望并使用旧 V"),
            ("always", "两者理论上必然相等，只能是算错了"),
            ("gamma", "Bellman 备份不使用折扣因子"),
        ],
    )
    count = 3
    s = b.section(
        "rlB",
        "2B 在同一轨迹上比较 MC 与 TD",
        8,
        "",
        common
        + f" first-visit MC 以前已对 A 记录 {count} 个回报，平均值为 {va}；把本轨迹加入后重新求平均。TD(0) 只使用本轨迹第一条转移。",
    )
    f(s, "mc_bias", "固定策略下完整回合的 MC 回报样本，通常具有哪种特点？", "unbiased", 1,
      "这里比较目标对真实策略价值的偏差，不是声称有限次样本平均必然等于真实价值。",
      [("unbiased", "完整回报是策略价值的无偏样本，但通常方差较大"),
       ("exact", "只要回合结束，一条回报就精确等于策略价值"),
       ("bootstrap", "MC 必须用旧 V(B) 构造目标，因此有自举偏差")])
    f(
        s,
        "mc_new",
        "加入本轨迹后的 MC 平均估计",
        (count * va + ga) / (count + 1),
        2,
        "旧总回报为旧均值乘旧样本数；新样本数增加 1。",
    )
    td = ra + gamma * vb
    f(s, "td_target", "A 的 TD(0) 目标", td, 2, "只用 r₁+γV(B)，V(B) 必须取给定旧值。")
    f(
        s,
        "td_new",
        "A 的 TD(0) 更新后估计",
        va + alpha * (td - va),
        2,
        "V′=V+α(目标−V)。",
    )
    f(s, "td_tradeoff", "与完整回报 MC 相比，一步 TD 的典型权衡是？", "bootstrap", 1,
      "TD 可在一步转移后更新；旧价值估计可能有误差，目标只采样一步。这里说典型权衡，不是所有 MDP 的严格方差排序。",
      [("bootstrap", "可在线更新；自举可能引入偏差，典型情况下方差较低"),
       ("wait", "必须等回合结束，且从不使用已有价值估计"),
       ("perfect", "目标始终无偏、零方差并精确等于真实价值")])
    q0 = r.choice([0.0, 0.5])
    qfinish = 1.0
    qother = 4.0
    s = b.section(
        "rlC",
        "2C Q-learning 的目标与更新",
        6,
        "",
        common
        + f" 另给旧 Q(A,左)={q0}，Q(B,结束)={qfinish}，Q(B,另一动作)={qother}。实际轨迹下一步选择了“结束”，但本问采用 Q-learning。",
    )
    qt = ra + gamma * max(qfinish, qother)
    f(
        s,
        "target",
        "Q(A,左) 的更新目标",
        qt,
        2,
        "Q-learning 目标取下一状态动作价值的最大值。",
    )
    f(
        s,
        "new",
        "更新后的 Q(A,左)",
        q0 + alpha * (qt - q0),
        2,
        "从旧 Q(A,左) 出发，只更新一次。",
    )
    f(
        s,
        "why",
        "实际下一动作不是贪心动作时，目标如何处理？",
        "max",
        1,
        "Q-learning 的目标策略与采样动作可以不同。",
        [
            ("max", "仍对 B 的所有动作取最大 Q"),
            ("actual", "改为取实际动作“结束”的 Q"),
            ("mean", "改为对 B 的两个 Q 取平均"),
        ],
    )
    f(
        s,
        "terminal",
        "若更新最后一步 Q(B,结束)，其目标是多少？",
        rb,
        1,
        "T 为终止状态，不再加入 γ·max Q(T,·)。",
    )
    theta = 0.0
    grad = 0.5
    delta = alpha * gamma * rb * grad
    s = b.section(
        "rlD",
        "2D DQN 机制与策略梯度",
        5,
        "",
        common
        + " 本小问另使用 B 上的参数化策略：π(结束|B;θ)=exp(θ)/(exp(θ)+1)，π(另一动作|B;θ)=1/(exp(θ)+1)。初始 θ=0。在 t=1 采样到“结束”，给定旧参数处 ∂logπ/∂θ=0.5。策略梯度更新：θ′=θ+α·γᵗ·Gₜ·∂logπ/∂θ。只做这一时刻的更新。",
    )
    f(s, "replay", "DQN 随机抽取经验回放小批次，主要缓解什么问题？", "correlation", 1,
      "相邻交互样本可能高度相关；回放随机抽样可减弱相关性，也可复用经验，但不保证完全独立同分布。",
      [("correlation", "连续样本的相关性，并提高历史经验复用率"),
       ("moving", "保证目标网络永远不再需要更新"),
       ("model", "必须预先知道环境转移概率")])
    f(
        s,
        "theta",
        "更新后的 θ′",
        theta + delta,
        2,
        "注意梯度上升的加号，以及 γᵗ 中 t=1。",
    )
    f(s, "target_network", "DQN 使用一段时间内固定的目标网络，主要目的是什么？", "stable", 1,
      "区分用于优化的在线网络与计算目标的旧网络；目标网络定期同步，不是永久固定。",
      [("stable", "减缓目标随在线网络每次更新而变化，使训练更稳定"),
       ("independent", "直接消除所有样本间的相关性"),
       ("never", "永久固定目标，保证训练收敛到最优策略")])
    f(
        s,
        "direction",
        "采样动作“结束”的概率如何变化？",
        "up",
        1,
        "本题回报为正，检查参数更新方向。",
        [("up", "增大"), ("down", "减小"), ("same", "不变")],
    )
    for section in b.sections:
        section["display_data"] = dict(gamma=gamma, alpha=alpha, ra=ra, rb=rb,
                                       va=va, vb=vb, vc=vc, count=count, q0=q0,
                                       qfinish=qfinish, qother=qother)
