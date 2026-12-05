"""HW1_2 NumPy 线性策略与价值模型。"""
from pathlib import Path
import copy
import numpy as np


def softmax(x):
    x = np.asarray(x, dtype=float)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def log_softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=1, keepdims=True))


class NumpyLinearModel:
    def __init__(self, observation_size, action_space_size, config=None, device='cpu', base_function=None):
        self.input_shape = (observation_size,) if isinstance(observation_size, int) else tuple(observation_size)
        self.input_size = int(np.prod(self.input_shape))
        self.base_function = base_function
        self.observation_size = self.features(np.zeros((1, *self.input_shape))).shape[1]
        self.action_size = action_space_size
        self.config = config
        self.device = 'cpu'
        self.w_pi = np.zeros((self.observation_size, self.action_size))
        self.b_pi = np.zeros(self.action_size)
        self.w_v = np.zeros(self.observation_size)
        self.b_v = np.zeros(1)

    def features(self, x):
        x = np.asarray(x, dtype=float)
        if x.ndim < 2 or len(x) == 0 or x[0].size != self.input_size or not np.isfinite(x).all():
            raise ValueError('输入必须为形状匹配、数值有限的非空批次。')
        x = x.reshape(len(x), -1)
        return np.asarray(self.base_function(x), dtype=float) if self.base_function else x

    def forward(self, x):
        x = self.features(x)
        return self.forward_pi(x), self.forward_v(x)

    def forward_pi(self, x):
        return softmax(x @ self.w_pi + self.b_pi)

    def forward_v(self, x):
        return np.tanh(x @ self.w_v.reshape(-1, 1) + self.b_v)

    def loss_pi(self, pi_pred, pi_trgt):
        # Public probability interface. Training uses log_softmax(logits) for extreme logits.
        return -float(np.mean(np.sum(np.asarray(pi_trgt) * np.log(np.maximum(pi_pred, np.finfo(float).tiny)), axis=1)))

    def loss_v(self, v_pred, v_trgt):
        """Q3A：输入均为 (B,1)，返回均方误差 float；不允许隐式广播。"""
        v_pred, v_trgt = np.asarray(v_pred), np.asarray(v_trgt)
        if v_pred.ndim != 2 or v_pred.shape[1] != 1 or v_pred.shape != v_trgt.shape or not len(v_pred):
            raise ValueError('价值预测和标签必须均为非空 (B,1)。')
        if not np.isfinite(v_pred).all() or not np.isfinite(v_trgt).all():
            raise ValueError('价值含非有限数。')
        # BEGIN STUDENT TODO: Q3A-loss
        B = v_pred.shape[0]
        error = v_pred - v_trgt
        return (1 / B) * np.sum(error**2)
        # END STUDENT TODO

    def grad_pi(self, X, pi_trgt, pi_pred):
        delta = (pi_pred - pi_trgt) / len(X)
        return X.T @ delta, delta.sum(axis=0)

    def grad_v(self, X, v_trgt):
        """Q3A：X 为已计算特征 (B,O)，标签 (B,1)；返回 (O,) 与 (1,) 梯度。"""
        v = self.forward_v(X)
        self.loss_v(v, v_trgt)  # shape check
        # BEGIN STUDENT TODO: Q3A-gradient
        B = X.shape[0]
        error = v - v_trgt
        dtanh = 1 - v**2
        grad1 = ((2 / B) * (X.T @ (error * dtanh))).reshape(-1)
        grad2 = np.array([(2 / B) * np.sum(error * dtanh)])
        return grad1, grad2
        # END STUDENT TODO

    def learn(self, lr, X, pi_trgt, pi_pred, v_trgt):
        X = self.features(X)
        dw, db = self.grad_pi(X, pi_trgt, pi_pred)
        dv, bv = self.grad_v(X, v_trgt)
        for key, g in [('w_pi', dw), ('b_pi', db), ('w_v', dv), ('b_v', bv)]:
            if g.shape != getattr(self, key).shape or not np.isfinite(g).all():
                raise ValueError('梯度形状或数值非法：' + key)
            getattr(self, key)[:] -= lr * g

    def weight_decay(self, a=0):
        for key in ['w_pi', 'b_pi', 'w_v', 'b_v']:
            getattr(self, key)[:] *= 1 - a

    def copy(self):
        return copy.deepcopy(self)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('wb') as f:
            np.savez_compressed(f, input_shape=self.input_shape, **{k: getattr(self, k) for k in ['w_pi','b_pi','w_v','b_v']})

    def load(self, path):
        with np.load(path, allow_pickle=False) as d:
            if tuple(d['input_shape']) != self.input_shape:
                raise ValueError('检查点输入形状不同。')
            values = {k: d[k].copy() for k in ['w_pi','b_pi','w_v','b_v']}
            for k, a in values.items():
                if a.shape != getattr(self, k).shape or not np.isfinite(a).all():
                    raise ValueError('检查点形状或数值非法：' + k)
            for k, a in values.items():
                setattr(self, k, a)
