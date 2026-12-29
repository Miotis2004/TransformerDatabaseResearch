"""H003. Adaptive spherical leaf retrieval under paired replacements."""
import h002 as h  # sets single-thread defaults before NumPy
import argparse
import csv
import hashlib
import io
import json
import platform
import sys
import zipfile
from pathlib import Path

import numpy as np
import scipy
from scipy.spatial import cKDTree
import sklearn

SEEDS = (4107, 5107, 6107)
STEPS = (.01, .025, .05, .10, .20)
PLAN = {'digits': [256, 512, 1024], 'mnist': [1024, 4096, 16384, 32768, 59000]}
METHODS = ('dense', 'spherical5', 'spherical10', 'adaptive', 'kd_approx')
COUNT = 100


def trace(tree, q):
    """Yield unique cumulative prefixes, sharing scores across expansions."""
    valid = np.flatnonzero(tree.count)
    means = h.scores(tree.means, q)
    order = valid[np.argsort(-means[valid], kind='stable')]
    ends = np.cumsum(tree.count[order])
    start = 0
    groups, chunks = [], []
    for k, budget in enumerate((*STEPS, 1.0)):
        stop = np.searchsorted(ends, max(h.K, budget * ends[-1])) + 1
        if stop == start:
            continue
        add = np.concatenate([tree.groups[i] for i in order[start:stop]])
        groups.append(add)
        chunks.append(h.scores(tree.x[add], q))
        ids, s = np.concatenate(groups), np.concatenate(chunks)
        start = stop
        if stop == len(order):
            yield len(STEPS), np.inf, ids, s
            return
        gap = np.partition(s, -h.K)[-h.K] - means[order[stop]]
        yield k, float(gap), ids, s
    raise RuntimeError('Incomplete traversal')


def calibrate(tree, queries):
    # Freeze one empirical cutoff per stage using only unresolved calibration cases.
    n = int(tree.count.sum())
    samples = []
    for q in queries:
        scores = h.scores(tree.x[:n], q)
        gold = set(h.top(np.arange(n), scores))
        sample = {}
        for k, gap, ids, s in trace(tree, q):
            if k == len(STEPS):
                break
            sample[k] = (gap, len(gold.intersection(h.top(ids, s))))
        samples.append(sample)
    remaining = set(range(len(samples)))
    cutoffs = []
    for k in range(len(STEPS)):
        pairs = [(samples[i][k], i) for i in remaining if k in samples[i]]
        pairs.sort(reverse=True)
        hits = 0
        stop = 0
        for j, ((gap, found), _) in enumerate(pairs, 1):
            if found < 8:
                break
            hits += found
            if j < len(pairs) and pairs[j][0][0] == gap:
                continue
            if j >= 10 and hits >= .995 * h.K * j:
                stop = j
        cutoffs.append(pairs[stop-1][0][0] if stop else None)
        remaining.difference_update(i for _, i in pairs[:stop])
    return cutoffs


def adaptive(tree, q, cutoffs):
    for k, gap, ids, s in trace(tree, q):
        if k == len(STEPS) or (cutoffs[k] is not None and gap >= cutoffs[k]):
            return h.top(ids, s), h.vote(s, tree.y[ids]), len(ids)


class BufferedKD:
    """Approximate compiled KD search with a short, exact change buffer."""
    def __init__(self, x, y, n):
        self.x, self.y, self.n = x, y, n
        self.base = cKDTree(x[:n])
        self.live = np.zeros(len(x), dtype=bool)
        self.live[:n] = True
        self.dead = 0
        self.added = set()

    def replace(self, old, new):
        self.live[old] = False
        self.live[new] = True
        if old < self.n:
            self.dead += 1
        else:
            self.added.remove(old)
        self.added.add(new)

    def search(self, q):
        # Overfetch for tombstones. Rerank live candidates plus all active inserts.
        _, idx = self.base.query(q, k=min(self.n, 64 + self.dead), eps=.3)
        ids = np.concatenate((idx[self.live[idx]], np.fromiter(self.added, dtype=int)))
        s = h.scores(self.x[ids], q)
        ix = np.lexsort((ids, -s))[:64]
        return h.top(ids[ix], s[ix]), h.vote(s[ix], self.y[ids[ix]]), None


def split(name, nrows, nq, seed):
    # The calibration pool stays disjoint from every evaluation seed.
    rng = np.random.default_rng(seed)
    ids = rng.permutation(nrows)[:max(PLAN[name])+COUNT]
    pool = np.random.default_rng(31003).permutation(nq)
    return ids, pool[:COUNT], rng.permutation(pool[COUNT:])[:COUNT]


def stage(name, seed, n, x, y, cal, test, labels):
    tree, build = h.measure(h.Index, x, y, n, 'spherical')
    kd, kd_build = h.measure(BufferedKD, x, y, n)
    thresholds, calibration = h.measure(calibrate, tree, cal)
    info = dict(dataset=name, seed=seed, n=n, cutoffs=thresholds,
                tree_ms=build, kd_ms=kd_build, calibration_ms=calibration)
    live = np.arange(n)
    packed, targets = x[:n].copy(), y[:n].copy()
    rng = np.random.default_rng(seed+n)
    rows = []
    for j, q in enumerate(test):
        slot = rng.integers(n)
        old, new = live[slot], n+j
        start = h.perf_counter_ns()
        live[slot] = new
        common = (h.perf_counter_ns()-start)/1e6
        start = h.perf_counter_ns()
        packed[slot], targets[slot] = x[new], y[new]
        dense_update = (h.perf_counter_ns()-start)/1e6
        tree_update = h.measure(tree.replace, old, new)[1]
        kd_update = h.measure(kd.replace, old, new)[1]
        tasks = {
            'dense': (h.evaluate, (packed, targets, live, q), dense_update),
            'spherical5': (tree.search, (q, .05), tree_update),
            'spherical10': (tree.search, (q, .10), tree_update),
            'adaptive': (adaptive, (tree, q, thresholds), tree_update),
            'kd_approx': (kd.search, (q,), kd_update),
        }
        results = {m: h.measure(tasks[m][0], *tasks[m][1]) for m in rng.permutation(METHODS)}
        ref, v, _ = results['dense'][0]
        for method, ((ids, u, scored), ms) in results.items():
            if len(set(ids)) != h.K or not kd.live[ids].all() or not np.isclose(u.sum(), 1):
                raise AssertionError((method, 'invalid result'))
            recall = len(set(ids).intersection(ref))/h.K
            err = float(abs(u-v).sum())
            if scored == n and (recall < 1 or err > 1e-10):
                raise AssertionError('Full scan mismatch')
            update = common + tasks[method][2]
            rows.append(dict(dataset=name, n=n, seed=seed, query=j, method=str(method),
                             accuracy=int(u.argmax()==labels[j]), recall=recall, l1=err,
                             scanned=None if scored is None else scored/n,
                             read_ms=ms, update_ms=update, mixed_ms=ms+update))
    if not np.array_equal(np.sort(np.concatenate(tree.groups)), np.sort(live)):
        raise AssertionError('Tree membership mismatch')
    if not np.array_equal(np.flatnonzero(kd.live), np.sort(live)):
        raise AssertionError('KD membership mismatch')
    return rows, info


def summarize(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r['dataset'], r['n'], r['method']), []).append(r)
    result = []
    for (name, n, method), group in sorted(groups.items()):
        ref = groups[name, n, 'dense']
        def data(k):
            return [r[k] for r in group]
        acc = np.mean(data('accuracy'))
        recall = np.mean(data('recall'))
        minimum = min(data('recall'))
        mixed = np.median(data('mixed_ms'))
        speed = np.median([r['mixed_ms'] for r in ref])/mixed
        passed = (recall >= .99-1e-12 and minimum >= .7 and speed >= 1.25
                  and acc+.010000001 >= np.mean([r['accuracy'] for r in ref]))
        scanned = None if method == 'kd_approx' else np.mean(data('scanned'))
        result.append(dict(dataset=name, n=n, method=method, queries=len(group),
                           accuracy=acc, recall=recall, min_recall=minimum, scanned=scanned,
                           l1=np.mean(data('l1')), read_ms=np.median(data('read_ms')),
                           update_ms=np.median(data('update_ms')), mixed_ms=mixed,
                           p95_ms=np.percentile(data('read_ms'), 95), speedup=speed,
                           screen_pass=bool(passed)))
    return result


def save(file, meta, rows):
    tmp = file.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('run.json', json.dumps(meta, indent=2, allow_nan=False))
        for filename, data in [('queries.csv', rows), ('summary.csv', summarize(rows))]:
            buf = io.StringIO(newline='')
            writer = csv.DictWriter(buf, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
            z.writestr(filename, buf.getvalue())
    tmp.replace(file)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--small', action='store_true')
    small = parser.parse_args().small
    file = Path('H003-small.zip' if small else 'H003-results.zip')
    meta = dict(complete=False, small=small, seeds=SEEDS, plan=PLAN, python=sys.version,
                platform=platform.platform(), numpy=np.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, stages=[], hashes={}, sources={})
    for p in map(Path, ('h003.py','h002.py','h001/test_hubs.py')):
        meta['sources'][p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    rows = []
    for name in (['digits'] if small else PLAN):
        x, q, y, t = h.get_data(name)
        meta['hashes'][name] = [hashlib.sha256(a.tobytes()).hexdigest() for a in (x,q,y,t)]
        for seed in SEEDS:
            ix, ca, ev = split(name, len(x), len(q), seed)
            train = x[ix].astype(float)
            pca = h.PCA(n_components=32, random_state=seed, svd_solver='randomized')
            pca.fit(train[:PLAN[name][0]])
            keys = h.unit(pca.transform(train))
            cal, test = [h.unit(pca.transform(q[i].astype(float))) for i in (ca,ev)]
            for n in PLAN[name]:
                print(name, seed, n, flush=True)
                trial, info = stage(name, seed, n, keys, y[ix].astype(int), cal, test, t[ev])
                rows.extend(trial)
                meta['stages'].append(info)
        meta['complete'] = small or name == 'mnist'
        save(file, meta, rows)
    print('Correctness checks passed. Return', file)


if __name__ == '__main__':
    main()
