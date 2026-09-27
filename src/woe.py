"""手写的 WOE 分箱。

约定:
- bad = 1 (违约), good = 0
- WOE_i = ln( (bad_i / bad_total) / (good_i / good_total) ),  WOE 越大 -> 越危险
- IV    = sum_i (bad_i/bad_total - good_i/good_total) * WOE_i
- 计数加 0.5 平滑, 防止某一箱全好或全坏时出现 ln(0)
"""
import numpy as np
import pandas as pd

MISSING = 'MISSING'


def _chi2(b1, n1, b2, n2):
    """两个相邻箱的 2x2 卡方统计量: 越小说明两箱违约率越接近, 越该合并。"""
    obs = np.array([[b1, n1 - b1], [b2, n2 - b2]], dtype=float)
    exp = obs.sum(1, keepdims=True) * obs.sum(0, keepdims=True) / obs.sum()
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.nansum((obs - exp) ** 2 / exp)


def _merge(bins, i):
    """把第 i 箱和第 i+1 箱合并。bins 是 [{'keys': [...], 'n':, 'bad':}] 的有序列表。"""
    a, b = bins[i], bins[i + 1]
    bins[i] = {'keys': a['keys'] + b['keys'], 'n': a['n'] + b['n'], 'bad': a['bad'] + b['bad']}
    del bins[i + 1]


def _coarsen(bins, total_n, max_bins, min_frac, monotonic):
    rate = lambda k: bins[k]['bad'] / bins[k]['n']
    pair_chi2 = lambda k: _chi2(bins[k]['bad'], bins[k]['n'], bins[k + 1]['bad'], bins[k + 1]['n'])

    # 1) 太小的箱(< min_frac)并入违约率更接近的邻居
    while len(bins) > 1:
        small = [k for k in range(len(bins)) if bins[k]['n'] < min_frac * total_n]
        if not small:
            break
        k = min(small, key=lambda k: bins[k]['n'])
        if k == 0:
            _merge(bins, 0)
        elif k == len(bins) - 1:
            _merge(bins, k - 1)
        else:
            left, right = abs(rate(k) - rate(k - 1)), abs(rate(k) - rate(k + 1))
            _merge(bins, k - 1 if left <= right else k)

    # 2) 单调: 违约率必须随箱序单调(方向由首尾两箱决定), 违反的相邻对中卡方最小的先合并
    if monotonic:
        while len(bins) > 2:
            up = rate(len(bins) - 1) >= rate(0)
            bad_pairs = [k for k in range(len(bins) - 1) if (rate(k + 1) < rate(k)) == up and rate(k + 1) != rate(k)]
            if not bad_pairs:
                break
            _merge(bins, min(bad_pairs, key=pair_chi2))

    # 3) 箱数上限: 相邻两箱卡方最小(最相似)的先合并 —— 即 ChiMerge
    while len(bins) > max_bins:
        _merge(bins, min(range(len(bins) - 1), key=pair_chi2))
    return bins


def fit_feature(x, y, kind, max_bins=6, min_frac=0.05, n_init=20, monotonic=True):
    """在训练数据上学出一个特征的分箱。返回 spec (dict), 之后用 transform 应用到任何数据。"""
    x = pd.Series(x).reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True).astype(int)
    total_n = len(x)
    miss = x.isna()
    spec = {'kind': kind}

    if kind == 'numeric':
        xs = x[~miss].astype(float)
        cuts = np.unique(np.quantile(xs, np.linspace(0, 1, n_init + 1)[1:-1]))
        edges = np.concatenate([[-np.inf], cuts, [np.inf]])
        idx = pd.cut(xs, edges, labels=False, right=True, duplicates='drop')
        g = pd.DataFrame({'i': idx, 'y': y[~miss]}).groupby('i')['y'].agg(['size', 'sum'])
        bins = [{'keys': [int(i)], 'n': int(r['size']), 'bad': int(r['sum'])} for i, r in g.iterrows()]
        bins = _coarsen(bins, total_n, max_bins, min_frac, monotonic)
        # 合并后每箱的右边界 = 该箱最后一个细箱的右边界
        spec['edges'] = [-np.inf] + [float(edges[b['keys'][-1] + 1]) for b in bins[:-1]] + [np.inf]
    else:
        # 类别型: 先按训练集违约率给类别排序, 再当成有序变量合并(排序后天然单调)
        xc = x.astype(object).where(~miss, MISSING)
        g = pd.DataFrame({'c': xc, 'y': y}).groupby('c')['y'].agg(['size', 'sum'])
        g = g.assign(rate=g['sum'] / g['size']).sort_values('rate')
        bins = [{'keys': [c], 'n': int(r['size']), 'bad': int(r['sum'])} for c, r in g.iterrows()]
        bins = _coarsen(bins, total_n, max_bins, min_frac, monotonic=False)
        spec['groups'] = [list(b['keys']) for b in bins]

    codes = _codes(x, spec)
    stats = pd.DataFrame({'code': codes, 'y': y}).groupby('code')['y'].agg(n='size', bad='sum')
    B, G = y.sum(), (1 - y).sum()
    stats['good'] = stats['n'] - stats['bad']
    stats['bad_rate'] = stats['bad'] / stats['n']
    stats['woe'] = np.log(((stats['bad'] + 0.5) / B) / ((stats['good'] + 0.5) / G))
    stats['iv'] = (stats['bad'] / B - stats['good'] / G) * stats['woe']
    spec['woe'] = {int(k): float(v) for k, v in stats['woe'].items()}
    spec['labels'] = {int(k): _label(spec, int(k)) for k in stats.index}
    spec['stats'] = stats
    spec['iv'] = float(stats['iv'].sum())
    return spec


def _codes(x, spec):
    """把原始值映射成箱号。数值型缺失值 -> 箱号 -1; 训练集没见过的类别 -> -2。"""
    x = pd.Series(x).reset_index(drop=True)
    if spec['kind'] == 'numeric':
        out = pd.cut(x.astype(float), spec['edges'], labels=False, right=True)
        return out.fillna(-1).astype(int)
    lookup = {c: i for i, grp in enumerate(spec['groups']) for c in grp}
    xc = x.astype(object).where(x.notna(), MISSING)
    return xc.map(lookup).fillna(-2).astype(int)


def _label(spec, code):
    if code == -1:
        return MISSING
    if code == -2:
        return 'UNSEEN'
    if spec['kind'] == 'numeric':
        lo, hi = spec['edges'][code], spec['edges'][code + 1]
        fmt = lambda v: f'{v:,.0f}' if abs(v) >= 1000 else f'{v:.4g}'
        if np.isinf(lo):
            return f'<= {fmt(hi)}'
        if np.isinf(hi):
            return f'> {fmt(lo)}'
        return f'({fmt(lo)}, {fmt(hi)}]'
    grp = spec['groups'][code]
    return ', '.join(map(str, grp)) if len(grp) <= 6 else ', '.join(map(str, grp[:6])) + f' ...(共{len(grp)}个)'


def transform(x, spec):
    """原始值 -> WOE。训练集里没出现过的箱(缺失/新类别)给 0, 即"不提供信息"。"""
    return _codes(x, spec).map(spec['woe']).fillna(0.0).to_numpy()


def bin_table(name, spec):
    t = spec['stats'].copy()
    t.insert(0, 'bin', [spec['labels'][k] for k in t.index])
    t.insert(0, 'feature', name)
    return t.reset_index()
