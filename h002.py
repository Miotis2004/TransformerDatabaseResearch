"""H002: paired CPU routing and pruning benchmark on unit vectors."""
from h001.test_hubs import get_data, top, K, BETA, EPS
import csv
import hashlib
import json
import platform
import sys
import zipfile
from pathlib import Path
from time import perf_counter_ns
import argparse

import numpy as np
import sklearn
from sklearn.decomposition import PCA

BUDGETS = (.01, .025, .05, .10, .20, .30, .40, .50)
LEAF_SIZE = 48


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError('Expected nonzero finite vectors')
    return x / norm


def scores(x, q):
    return np.einsum('ij,j->i', x, q)


def vote(s, y):
    w = np.exp(BETA * (s - 1))
    return np.bincount(y, weights=w, minlength=10) / w.sum()


def evaluate(x, y, ids, q):
    s = scores(x, q)
    return top(ids, s), vote(s, y), len(ids)


class Index:
    """Fixed split rules, mutable leaves, vectorized leaf summaries."""

    def __init__(self, x, y, n, method):
        self.x = x
        self.y = y
        self.method = method
        self.groups = []
        self.root = self.split(np.arange(n))
        shape = (len(self.groups), x.shape[1])
        self.means, self.lo, self.hi = [np.empty(shape) for _ in range(3)]
        self.radius = np.empty(shape[0])
        self.count = np.empty(shape[0], dtype=int)
        for i in range(shape[0]):
            self.refresh(i)

    def split(self, ids):
        if len(ids) <= LEAF_SIZE:
            self.groups.append(ids)
            return len(self.groups) - 1
        z = self.x[ids]
        if self.method == 'median':
            direction = np.zeros(z.shape[1])
            direction[z.var(0).argmax()] = 1
        else:
            # Spherical two-means directions with balanced median cut.
            direction = z[0] - z[np.argmin(scores(z, z[0]))]
            for _ in range(4):
                pos = scores(z, direction) > 0
                if not pos.any() or pos.all():
                    break
                centers = np.array([z[pos].mean(0), z[~pos].mean(0)])
                if np.linalg.norm(centers, axis=1).min() < 1e-12:
                    break
                a, b = unit(centers)
                direction = a - b
        s = scores(z, direction)
        order = np.lexsort((ids, s))
        mid = len(ids) // 2
        pivot = order[mid]
        return (direction, (s[pivot], ids[pivot]),
                self.split(ids[order[:mid]]), self.split(ids[order[mid:]]))

    def route(self, key):
        node = self.root
        while isinstance(node, tuple):
            direction, cut, left, right = node
            value = scores(self.x[key:key+1], direction)[0]
            node = left if (value, key) < cut else right
        return node

    def refresh(self, i):
        z = self.x[self.groups[i]]
        self.count[i] = len(z)
        if len(z):
            self.means[i] = z.mean(0)
            self.lo[i], self.hi[i] = z.min(0), z.max(0)
            self.radius[i] = np.linalg.norm(z - self.means[i], axis=1).max()

    def replace(self, old, new):
        a, b = self.route(old), self.route(new)
        self.groups[a] = self.groups[a][self.groups[a] != old]
        self.groups[b] = np.append(self.groups[b], new)
        for i in {a, b}:
            self.refresh(i)

    def upper(self, q, kind):
        if kind == 'box':
            gap = np.maximum(0, np.maximum(self.lo - q, q - self.hi))
            d2 = np.einsum('ij,ij->i', gap, gap)
        else:
            d2 = np.maximum(0, np.linalg.norm(self.means - q, axis=1) - self.radius)**2
        return np.minimum(1., 1. - .5*d2 + 1e-12)

    def search(self, q, mode, kind=None):
        active = np.flatnonzero(self.count)
        if isinstance(mode, float):
            order = active[np.argsort(-scores(self.means[active], q), kind='stable')]
            sizes = np.cumsum(self.count[order])
            end = np.searchsorted(sizes, max(K, mode*sizes[-1])) + 1
            ids = np.concatenate([self.groups[i] for i in order[:end]])
            return evaluate(self.x[ids], self.y[ids], ids, q)

        ub = self.upper(q, kind)
        order = active[np.argsort(-ub[active], kind='stable')]
        masses = self.count[order] * np.exp(BETA * (ub[order]-1))
        tail = np.r_[np.cumsum(masses[::-1])[::-1], 0.]
        pieces, values = [], []
        mass = 0.
        leaders = np.empty(0)
        # Disjoint batches. No prefix is scored twice.
        for start in range(0, len(order), 8):
            end = min(start+8, len(order))
            ids = np.concatenate([self.groups[i] for i in order[start:end]])
            s = scores(self.x[ids], q)
            pieces.append(ids)
            values.append(s)
            mass += np.exp(BETA*(s-1)).sum()
            pool = np.concatenate((leaders, s))
            leaders = np.partition(pool, max(0, len(pool)-K))[-K:]
            exact = end == len(order) or leaders.min() > ub[order[end]]
            accurate = 2*tail[end] <= EPS*(mass+tail[end])
            if len(leaders) == K and (mode == 'vote' or exact) and (mode == 'top' or accurate):
                break
        ids, s = np.concatenate(pieces), np.concatenate(values)
        return top(ids, s), vote(s, self.y[ids]), len(ids)


def measure(fn, *args):
    start = perf_counter_ns()
    result = fn(*args)
    return result, (perf_counter_ns() - start)/1e6


def stream(x, y, queries, labels, n, seed, dataset):
    live = np.arange(n)
    packed, targets = x[:n].copy(), y[:n].copy()
    rng = np.random.default_rng(seed+n)
    indexes = {}
    builds = {}
    for method in ('median', 'spherical'):
        tree, builds[method] = measure(Index, x, y, n, method)
        indexes[method] = tree
    rows = []
    for j, q in enumerate(queries):
        slot = rng.integers(n)
        new, old = n+j, live[slot]
        updates = {}
        start = perf_counter_ns()
        live[slot] = new
        updates['gather'] = (perf_counter_ns()-start)/1e6
        start = perf_counter_ns()
        packed[slot], targets[slot] = x[new], y[new]
        updates['dense'] = updates['gather'] + (perf_counter_ns()-start)/1e6
        for m, tree in indexes.items():
            updates[m] = measure(tree.replace, old, new)[1] + updates['gather']
        tasks = [('dense','scan',evaluate,(packed,targets,live,q)),
                 ('gather','scan',lambda: evaluate(x[live],y[live],live,q),())]
        for m, tree in indexes.items():
            tasks.extend((m, f'p{100*b:g}', tree.search, (q,b)) for b in BUDGETS)
            tasks.extend((m, kind+'_'+mode, tree.search, (q,mode,kind))
                         for kind in ('box','sphere') for mode in ('top','vote','both'))
        rng.shuffle(tasks)
        results = {(m,policy): measure(fn,*args) for m,policy,fn,args in tasks}
        ref, v, _ = results['dense','scan'][0]
        for (m,policy), ((ids,u,count),ms) in results.items():
            recall = len(set(ref)&set(ids))/K
            err = float(np.abs(v-u).sum())
            if policy.endswith(('top','both','scan')) and recall != 1:
                raise AssertionError((m,policy,j,recall))
            if policy.endswith(('vote','both','scan')) and err > EPS + 1e-10:
                raise AssertionError((m,policy,j,err))
            rows.append(dict(dataset=dataset,n=n,seed=seed,query=j,index=m,policy=policy,
                             accuracy=int(u.argmax()==labels[j]),recall=recall,l1=err,
                             scanned=count/n,read_ms=ms,update_ms=updates[m],
                             mixed_ms=ms+updates[m],extra_index_build_ms=builds.get(m,0)))
    for tree in indexes.values():
        if not np.array_equal(np.sort(np.concatenate(tree.groups)),np.sort(live)):
            raise AssertionError('Membership mismatch')
    return rows


def summarize(rows):
    groups = {}
    for r in rows:
        key = tuple(r[k] for k in ('dataset','n','index','policy'))
        groups.setdefault(key, []).append(r)
    output = []
    for key, group in sorted(groups.items()):
        s = dict(zip(('dataset','n','index','policy'),key))
        s['queries'] = len(group)
        for k in ('accuracy','recall','scanned','l1','read_ms','update_ms','mixed_ms','extra_index_build_ms'):
            agg = np.median if k.endswith('_ms') else np.mean
            s[k] = float(agg([r[k] for r in group]))
        s['p95_read_ms'] = float(np.percentile([r['read_ms'] for r in group],95))
        s['max_l1'] = max(r['l1'] for r in group)
        output.append(s)
    baseline = {(s['dataset'],s['n']):s for s in output if s['index']=='dense'}
    for s in output:
        ref = baseline[s['dataset'],s['n']]
        s['speedup'] = ref['mixed_ms']/s['mixed_ms']
        s['screen_pass'] = bool(s['index'] in ('median','spherical') and
                                s['recall'] >= .95 and s['accuracy']+0.020000001 >= ref['accuracy']
                                and s['speedup']>1)
    return output


def save(rows, meta, file):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import io
    summary = summarize(rows)
    tmp = file.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('run.json',json.dumps(meta,indent=2))
        for name, data in [('queries',rows),('summary',summary)]:
            buf = io.StringIO(newline='')
            writer = csv.DictWriter(buf,fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
            z.writestr(name+'.csv',buf.getvalue())
        for dataset in sorted({r['dataset'] for r in summary}):
            fig, axes = plt.subplots(1,2,figsize=(12,5))
            for method in ('median','spherical'):
                for n in sorted({r['n'] for r in summary if r['dataset']==dataset}):
                    a = sorted([r for r in summary if r['dataset']==dataset and r['n']==n
                                and r['index']==method and r['policy'].startswith('p')],
                               key=lambda r:r['scanned'])
                    for ax,k in zip(axes,('scanned','mixed_ms')):
                        ax.plot([r[k] for r in a],[r['recall'] for r in a],'.-',
                                label=f'{method} {n}')
            for ax,name in zip(axes,('Fraction scored','Median read + replacement (ms)')):
                ax.set(xlabel=name,ylabel='Mean top-10 recall',ylim=(0,1.04))
                ax.axhline(.95,ls=':',color='black')
                ax.grid(alpha=.2)
            axes[1].set_xscale('log')
            axes[0].legend(fontsize=8)
            fig.suptitle('H002 budget sweep | '+dataset)
            fig.tight_layout()
            png = io.BytesIO()
            fig.savefig(png,format='png')
            plt.close(fig)
            z.writestr(dataset+'.png',png.getvalue())
    tmp.replace(file)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--small',action='store_true',help='offline UCI pilot after installation')
    parser.add_argument('--queries',type=int,default=100)
    args = parser.parse_args()
    if not 1 <= args.queries <= 300:
        parser.error('Use 1 to 300 queries')
    file = Path('H002-small.zip' if args.small else 'H002-results.zip')
    seeds = [4107,5107,6107]
    plan = [('digits',[256,512,1024])]
    if not args.small:
        plan.append(('mnist',[1024,4096,16384,32768]))
    meta = dict(plan=plan,seeds=seeds,queries=args.queries,python=sys.version,
                platform=platform.platform(),numpy=np.__version__,sklearn=sklearn.__version__,
                completed=[],complete=False,hashes={},sources={})
    for p in (Path(__file__),Path('h001/test_hubs.py')):
        meta['sources'][p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    rows = []
    for name,sizes in plan:
        x,q,y,t = get_data(name)
        meta['hashes'][name] = [hashlib.sha256(a.tobytes()).hexdigest() for a in (x,q,y,t)]
        for seed in seeds:
            rng = np.random.default_rng(seed)
            ix = rng.permutation(len(x))[:max(sizes)+args.queries]
            iq = rng.permutation(len(q))[:args.queries]
            train = x[ix].astype(float)
            pca = PCA(n_components=32,random_state=seed,svd_solver='randomized').fit(train[:sizes[0]])
            keys = unit(pca.transform(train))
            queries = unit(pca.transform(q[iq].astype(float)))
            for n in sizes:
                print(name,seed,n,flush=True)
                rows.extend(stream(keys,y[ix].astype(int),queries,t[iq],n,seed,name))
                meta['completed'].append([name,seed,n])
        meta['complete'] = name == plan[-1][0]
        save(rows,meta,file)
    print('Correctness checks passed. Return',file)


if __name__ == '__main__':
    main()
