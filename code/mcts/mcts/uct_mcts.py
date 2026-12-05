"""UCT 搜索公共基线。"""

from __future__ import annotations
import numpy as np
from .node import MCTSNode
from .config import MCTSConfig
from .puct_mcts import legal_policy, terminal_value, PUCTMCTS
from env.base_env import EPS


class UCTMCTSConfig(MCTSConfig):
    def __init__(self, n_rollout=1, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_rollout = n_rollout


class UCTMCTS:
    def __init__(self, init_env, config=None, root=None, rng=None, cancel=None):
        self.config = config or UCTMCTSConfig(n_search=16)
        if self.config.n_search < 1 or self.config.n_rollout < 1:
            raise ValueError("搜索和 rollout 次数至少为 1。")
        self.root = root or MCTSNode(None, init_env.fork(), 0)
        self.root.cut_parent()
        self.rng = rng if rng is not None else np.random.default_rng(2026)
        self.cancel = cancel

    def init_tree(self, init_env):
        self.root = MCTSNode(None, init_env.fork(), 0)

    def uct_action_select(self, node):
        ids = np.flatnonzero(node.action_mask)
        unvisited = ids[node.child_N_visit[ids] == 0]
        if len(unvisited):
            return int(self.rng.choice(unvisited))
        n = node.child_N_visit[ids]
        score = node.child_V_total[ids] / n + self.config.C * np.sqrt(
            np.log(max(1, n.sum())) / n
        )
        return int(ids[np.argmax(score)])

    def rollout(self, node):
        game = node.env.fork()
        start = game.current_player
        while not game.ended:
            if self.cancel:
                self.cancel()
            actor = game.current_player
            action = int(self.rng.choice(np.flatnonzero(game.action_mask)))
            _, reward, done = game.step(action, return_obs=False)
            if done:
                return EPS if abs(reward) == EPS else float(reward) * actor * start
        raise RuntimeError("rollout 输入应为非终局。")

    def backup(self, node, value):
        PUCTMCTS.backup(node, 0.0 if abs(value) == EPS else value)

    def pick_leaf(self):
        node = self.root
        while not node.done:
            action = self.uct_action_select(node)
            if not node.has_child(action):
                return node.add_child(action)
            node = node.get_child(action)
        return node

    def get_policy(self, node=None):
        node = node or self.root
        return legal_policy(node.child_N_visit, node.action_mask)

    def get_subtree(self, action):
        c = self.root.get_child(action)
        return (
            None
            if c is None
            else type(self)(c.env, self.config, c, self.rng, self.cancel)
        )

    def search(self):
        if self.root.done:
            raise ValueError("不能搜索终局。")
        for _ in range(self.config.n_search):
            if self.cancel:
                self.cancel()
            leaf = self.pick_leaf()
            value = (
                terminal_value(leaf)
                if leaf.done
                else float(
                    np.mean(
                        [
                            0.0 if abs(v) == EPS else v
                            for v in [
                                self.rollout(leaf) for _ in range(self.config.n_rollout)
                            ]
                        ]
                    )
                )
            )
            self.backup(leaf, value)
        return self.get_policy()
