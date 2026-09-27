"""风控常用指标: KS、AUC、PSI。约定分数/概率越大 = 越危险(除非另外说明)。"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def ks_curve(y, risk):
    """按风险从高到低排序, 逐人累计: 已覆盖的坏人占全部坏人的比例、已覆盖的好人占全部好人的比例。
    两条累计曲线的最大差距就是 KS。"""
    y = np.asarray(y)
    order = np.argsort(-np.asarray(risk), kind='mergesort')
    ys, rs = y[order], np.asarray(risk)[order]
    cum_bad = np.cumsum(ys) / ys.sum()
    cum_good = np.cumsum(1 - ys) / (1 - ys).sum()
    # 同分的人必须一起进出, 只在分数变化处取点
    last_of_tie = np.r_[rs[1:] != rs[:-1], True]
    return pd.DataFrame({'pop_share': (np.arange(len(ys)) + 1)[last_of_tie] / len(ys),
                         'cum_bad': cum_bad[last_of_tie], 'cum_good': cum_good[last_of_tie],
                         'risk': rs[last_of_tie]})


def ks(y, risk):
    c = ks_curve(y, risk)
    return float((c['cum_bad'] - c['cum_good']).max())


def auc(y, risk):
    return float(roc_auc_score(y, risk))


def summary(y, risk):
    return {'AUC': auc(y, risk), 'KS': ks(y, risk)}


def psi(expected, actual, bins=10):
    """PSI: 按 expected(通常是训练集)的分位数切 bins 段, 比较两边每段人数占比的差异。"""
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(((a - e) * np.log(a / e)).sum())
