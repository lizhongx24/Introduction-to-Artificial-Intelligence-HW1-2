"""NumPy 线性策略与价值模型训练器。"""
from pathlib import Path
import copy
import numpy as np
from .linear_model import log_softmax


class NumpyModelTrainingConfig:
    def __init__(self, lr=.03, epochs=4, batch_size=128, weight_decay=.001):
        self.lr, self.epochs, self.batch_size, self.weight_decay = lr, epochs, batch_size, weight_decay


class NumpyLinearModelTrainer:
    def __init__(self, observation_size, action_size, net, config=None):
        self.observation_size = (observation_size,) if isinstance(observation_size, int) else tuple(observation_size)
        self.action_size, self.net = action_size, net
        self.config = config or NumpyModelTrainingConfig()
        self.seed = 2026
        self.progress = self.cancel = None
        self.history = []

    @property
    def device(self):
        return 'cpu'

    def to(self, device):
        if str(device) != 'cpu':
            raise ValueError('NumPy 训练器仅支持 CPU。')
        return self

    def copy(self):
        other = type(self)(self.observation_size, self.action_size, self.net.copy(), copy.deepcopy(self.config))
        other.seed = self.seed
        return other

    def predict(self, observation):
        p, v = self.net.forward(np.asarray(observation).reshape(1, *self.observation_size))
        return p[0], v[0]

    def train(self, examples):
        if not examples:
            raise ValueError('训练样本为空。')
        x, p, z = zip(*examples)
        x, p, z = np.asarray(x), np.asarray(p, float), np.asarray(z, float).reshape(-1, 1)
        if p.shape != (len(x), self.action_size) or np.any(p < 0) or not np.allclose(p.sum(axis=1), 1):
            raise ValueError('策略标签非法。')
        if not all(np.isfinite(a).all() for a in [x,p,z]) or np.any(np.abs(z) > 1):
            raise ValueError('训练数据数值非法。')
        c = self.config
        if c.batch_size < 1 or c.epochs < 1 or not 0 < c.lr <= 1 or not 0 <= c.weight_decay < 1:
            raise ValueError('训练配置非法。')
        rng = np.random.default_rng(self.seed)
        self.history = []; updates = 0
        for epoch in range(c.epochs + 1):
            if self.cancel: self.cancel()
            features = self.net.features(x)
            _, v = self.net.forward(x)
            row = dict(epoch=epoch, updates=updates, train=dict(
                policy_loss=-float(np.mean(np.sum(p * log_softmax(features @ self.net.w_pi + self.net.b_pi), axis=1))),
                value_loss=self.net.loss_v(v, z)))
            self.history.append(row)
            if self.progress: self.progress(row)
            if epoch == c.epochs: break
            # Use floor-sized batches, sampling with replacement.
            # Preserve one update for tiny public-check datasets.
            for _ in range(max(1, len(x) // c.batch_size)):
                if self.cancel: self.cancel()
                ids = rng.integers(len(x), size=c.batch_size)
                pred, _ = self.net.forward(x[ids])
                self.net.learn(c.lr, x[ids], p[ids], pred, z[ids])
                self.net.weight_decay(c.weight_decay)
                updates += 1
        return self.history

    def save_checkpoint(self, folder='checkpoint', filename='checkpoint.pth.tar'):
        self.net.save(Path(folder) / filename)

    def load_checkpoint(self, folder='checkpoint', filename='checkpoint.pth.tar'):
        self.net.load(Path(folder) / filename)
