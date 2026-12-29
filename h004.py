"""H004: paired sustained operation. Run from repository root."""
import h003 as a
from h003 import h, np
import argparse
import csv
import hashlib
import io
import json
import platform
import sys
import zipfile
from pathlib import Path
from time import perf_counter_ns
from sklearn.datasets import fetch_covtype
from sklearn.preprocessing import StandardScaler

FULL = {'mnist': [59000], 'covtype': [131072, 262144]}
SMALL = {'digits': [512, 1024]}
METHODS = ('dense', 'original', 'packed')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def data(name):
    if name != 'covtype':
        return h.get_data(name)
    x, y = fetch_covtype(return_X_y=True)
    order = np.random.default_rng(4004).permutation(len(x))
    train, test = order[6000:], order[:6000]
    return x[train], x[test], y[train].astype(int)-1, y[test].astype(int)-1


def prepare(raw, name, seed, sizes, count):
    x, q, y, labels = raw
    # Avoid reusing MNIST queries from H001, H002 and H003.
    available = np.arange(len(q))
    if name == 'mnist':
        used = set()
        for s in a.SEEDS:
            rng = np.random.default_rng(s)
            rng.permutation(len(x))
            used.update(rng.permutation(len(q))[:100])
            _, ca, ev = a.split(name, len(x), len(q), s)
            used.update(ca)
            used.update(ev)
        available = np.setdiff1d(available, list(used))
    pool = np.random.default_rng(44004).permutation(available)
    rng = np.random.default_rng(seed)
    cal = pool[:100]
    test = rng.permutation(pool[100:])[:count]
    ix = rng.permutation(len(x))[:max(sizes)+count]
    if len(test) != count or len(ix) <= max(sizes):
        raise ValueError('Insufficient disjoint data')
    train = x[ix].astype(float)
    queries = q[np.r_[cal, test]].astype(float)
    fit = train[:min(4096, sizes[0])]
    if name == 'covtype':
        scale = StandardScaler().fit(fit)
        train = scale.transform(train)
        queries = scale.transform(queries)
        fit = train[:len(fit)]
    model = h.PCA(n_components=32, random_state=seed, svd_solver='randomized').fit(fit)
    z = h.unit(model.transform(queries))
    return h.unit(model.transform(train)), y[ix].astype(int), z[:100], z[100:], labels[test]


def fallback(tree, q, cuts, packed, targets, live):
    # Never traverse the remaining leaves when no later cutoff can fire.
    last = max((k for k, v in enumerate(cuts) if v is not None), default=-1)
    if last >= 0:
        for k, gap, ids, s in a.trace(tree, q):
            if k == len(cuts) or (cuts[k] is not None and gap >= cuts[k]):
                return h.top(ids, s), h.vote(s, tree.y[ids]), len(ids)
            if k >= last:
                break
        extra = len(ids)
    else:
        extra = 0
    best, v, n = h.evaluate(packed, targets, live, q)
    return best, v, n+extra


def edits(size, total, count, seed):
    # Each inactive ID is used once before previously removed IDs are recycled.
    rng = np.random.default_rng(seed+size)
    queue = list(range(size, total))
    live = np.arange(size)
    for j in range(count):
        slot = int(rng.integers(size))
        old, new = int(live[slot]), queue[j]
        queue.append(old)
        live[slot] = new
        yield slot, old, new


def trial(prepared, name, n, seed):
    x, y, cal, test, labels = prepared
    live = np.arange(n)
    start = perf_counter_ns()
    packed, targets = x[:n].copy(), y[:n].copy()
    copy_ms = (perf_counter_ns()-start)/1e6
    tree, build = h.measure(h.Index, x, y, n, 'spherical')
    cuts, calibration = h.measure(a.calibrate, tree, cal)
    setup = dict(dense=copy_ms, original=build+calibration, packed=build+calibration+copy_ms)
    info = dict(dataset=name, n=n, seed=seed, cutoffs=cuts, build_ms=build,
                calibration_ms=calibration, setup_ms=setup, fresh=min(len(test),len(x)-n))
    order = np.random.default_rng(seed+19)
    rows = []
    for j, (slot, old, new) in enumerate(edits(n, len(x), len(test), seed)):
        q = test[j]
        start = perf_counter_ns()
        live[slot] = new
        common = (perf_counter_ns()-start)/1e6
        start = perf_counter_ns()
        packed[slot], targets[slot] = x[new], y[new]
        update = (perf_counter_ns()-start)/1e6
        tree_ms = h.measure(tree.replace, old, new)[1]
        jobs = dict(dense=(h.evaluate, (packed, targets, live, q), update),
                    original=(a.adaptive, (tree, q, cuts), tree_ms),
                    packed=(fallback, (tree, q, cuts, packed, targets, live), tree_ms+update))
        result = {m:h.measure(jobs[m][0], *jobs[m][1]) for m in order.permutation(METHODS)}
        gold, v, _ = result['dense'][0]
        original, base, _ = result['original'][0]
        alt, w, _ = result['packed'][0]
        if not np.array_equal(original, alt) or not np.allclose(base, w, atol=1e-10, rtol=0):
            raise AssertionError(('fallback disagreement', j))
        for m in METHODS:
            (ids, u, scored), ms = result[m]
            recall = len(set(ids).intersection(gold))/h.K
            err = float(np.abs(v-u).sum())
            if scored >= n and (recall != 1 or err > 1e-10):
                raise AssertionError(('full scan disagreement', j))
            change = common + jobs[m][2]
            rows.append(dict(dataset=name, n=n, seed=seed, query=j, method=m,
                             accuracy=int(u.argmax()==labels[j]), recall=recall, l1=err,
                             scored_ratio=scored/n, read_ms=ms, update_ms=change,
                             mixed_ms=ms+change))
        if (j+1) % 1000 == 0:
            print('  completed', j+1, flush=True)
    if not np.array_equal(np.sort(np.concatenate(tree.groups)), np.sort(live)):
        raise AssertionError('Tree membership mismatch')
    if not np.array_equal(packed,x[live]) or not np.array_equal(targets,y[live]):
        raise AssertionError('Packed data mismatch')
    info['largest_leaf'] = int(tree.count.max())
    return info, rows


def summarize(info, rows):
    base = None
    for method in METHODS:
        records = [r for r in rows if r['method']==method]
        setup = info['setup_ms'][method]
        total = setup + sum(r['mixed_ms'] for r in records)
        acc = np.mean([r['accuracy'] for r in records])
        if method == 'dense':
            base = total, acc
        recall = np.mean([r['recall'] for r in records])
        worst = min(r['recall'] for r in records)
        speedup = base[0]/total
        passed = speedup >= 1.25 and recall >= .99-1e-12 and worst >= .7 and acc+.010000001 >= base[1]
        yield dict(dataset=info['dataset'], n=info['n'], seed=info['seed'], method=method,
                   operations=len(records), accuracy=acc, recall=recall, min_recall=worst,
                   setup_ms=setup, cumulative_ms=total, speedup=speedup,
                   p95_read_ms=np.percentile([r['read_ms'] for r in records],95),
                   full_scans=sum(r['scored_ratio']>=1 for r in records), screen_pass=bool(passed))


def windows(info, rows):
    for method in METHODS:
        data = [r for r in rows if r['method']==method]
        cumulative = info['setup_ms'][method]
        for i in range(0,len(data),500):
            block = data[i:i+500]
            cumulative += sum(r['mixed_ms'] for r in block)
            yield dict(dataset=info['dataset'], n=info['n'], seed=info['seed'], method=method,
                       through=i+len(block), cumulative_ms=cumulative,
                       mean_recall=np.mean([r['recall'] for r in block]),
                       mean_work=np.mean([r['scored_ratio'] for r in block]),
                       mean_update_ms=np.mean([r['update_ms'] for r in block]),
                       p95_read_ms=np.percentile([r['read_ms'] for r in block],95))


def write_archive(dest, manifest, checkpoints):
    tmp = dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:
        stages, rows, totals, blocks = [], [], [], []
        for p in checkpoints:
            info, batch = json.loads(p.read_text())
            stages.append(info)
            totals.extend(summarize(info,batch))
            blocks.extend(windows(info,batch))
            rows.extend(batch)
        z.writestr('run.json',json.dumps(dict(manifest, stages=stages, complete=True),indent=2))
        for name, values in [('summary',totals),('windows',blocks),('queries',rows)]:
            buf = io.StringIO(newline='')
            writer = csv.DictWriter(buf,fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
            z.writestr(name+'.csv',buf.getvalue())
    tmp.replace(dest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--small',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    plan = SMALL if args.small else FULL
    count = 100 if args.small else 5000
    stem = 'H004-small' if args.small else 'H004-results'
    meta = dict(plan=plan, seeds=a.SEEDS, operations=count, python=sys.version,
                platform=platform.platform(), numpy=np.__version__, scipy=a.scipy.__version__,
                sklearn=a.sklearn.__version__, hashes={}, sources={})
    for file in ('h004.py','h003.py','h002.py','h001/test_hubs.py'):
        meta['sources'][file] = digest(Path(file).read_bytes())
    folder = Path('runs')/stem
    folder.mkdir(parents=True, exist_ok=True)
    checkpoints = []
    for name, sizes in plan.items():
        raw = data(name)
        meta['hashes'][name] = [digest(arr.tobytes()) for arr in raw]
        tag = digest(json.dumps(meta,sort_keys=True).encode())[:20]
        for seed in a.SEEDS:
            ready = None
            for n in sizes:
                p = folder/f'{tag}-{name}-{seed}-{n}.json'
                checkpoints.append(p)
                if args.resume and p.exists():
                    print('Reusing',p.name,flush=True)
                    continue
                print(name, seed, n, flush=True)
                if ready is None:
                    ready = prepare(raw,name,seed,sizes,count)
                result = trial(ready,name,n,seed)
                tmp = p.with_suffix('.tmp')
                tmp.write_text(json.dumps(result,allow_nan=False))
                tmp.replace(p)
    dest = Path(stem+'.zip')
    write_archive(dest,meta,checkpoints)
    print('Correctness checks passed. Return',dest)


if __name__ == '__main__':
    main()
