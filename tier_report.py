"""Render a verified tier appendix from an H001-H004 result archive."""
import csv
import hashlib
import io
import json
import statistics as st
import sys
import zipfile
from collections import defaultdict
from pathlib import Path


def sustained(path, meta, data):
    from h004 import FULL, SMALL, METHODS, summarize, a
    small = meta['plan']==SMALL
    plan = SMALL if small else FULL
    count = 100 if small else 5000
    expected = {(d,n,s) for d,ns in plan.items() for n in ns for s in a.SEEDS}
    if not meta['complete'] or meta['plan']!=plan or meta['operations']!=count:
        raise ValueError('Unexpected H004 plan')
    groups = defaultdict(list)
    for r in data:
        for k in ('n','seed','query','accuracy'):
            r[k] = int(r[k])
        for k in ('read_ms','mixed_ms','recall','scored_ratio'):
            r[k] = float(r[k])
        groups[r['dataset'],r['n'],r['seed']].append(r)
    stages = {(i['dataset'],i['n'],i['seed']):i for i in meta['stages']}
    if set(groups)!=expected or set(stages)!=expected or len(meta['stages'])!=len(expected):
        raise ValueError('Stage mismatch')
    out = ['# H004 | '+('Development digits pilot' if small else 'Sustained operation'),
           '',f'{count:,} paired replacements and reads per seed. Times include setup in the total. P95 measures reads only. The full column counts queries scoring at least one hub of records.',
           '', 'Archive SHA-256 `'+hashlib.sha256(path.read_bytes()).hexdigest()+'`']
    for d, ns in plan.items():
        for n in ns:
            out.extend(['',f'## {d} | {n:,} records','',
                        '| Seed | Policy | Accuracy % | Recall % | Worst % | Full | P95 ms | Setup ms | Total ms | Speedup |',
                        '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
            for seed in a.SEEDS:
                key = d,n,seed
                batch = groups[key]
                if len(batch)!=count*len(METHODS) or {(r['query'],r['method']) for r in batch}!={(j,m) for j in range(count) for m in METHODS}:
                    raise ValueError('Unpaired rows')
                for r in summarize(stages[key],batch):
                    out.append(f"| {seed} | {r['method']} | {100*r['accuracy']:.2f} | {100*r['recall']:.2f} | {100*r['min_recall']:.0f} | {r['full_scans']} | {r['p95_read_ms']:.3f} | {r['setup_ms']:.2f} | {r['cumulative_ms']:.2f} | {r['speedup']:.3f}× |")
    return '\n'.join(out)+'\n'


def render(path):
    with zipfile.ZipFile(path) as z:
        meta = json.loads(z.read('run.json'))
        data = list(csv.DictReader(io.StringIO(z.read('queries.csv').decode())))
    if "operations" in meta:
        return sustained(path, meta, data)
    version = 3 if 'stages' in meta else 2 if 'sources' in meta else 1
    small = version == 3 and meta['small']
    if version > 1 and not meta['complete']:
        raise ValueError('Incomplete run')
    sizes = {'digits':[256,512,1024]}
    if not small:
        sizes['mnist'] = [1024,4096,16384,32768] + ([59000] if version == 3 else [])
    seeds = [4107] if version == 1 else [4107,5107,6107]
    expected = {(d,n,s,j) for d,ns in sizes.items() for n in ns for s in seeds for j in range(100)}
    seen = defaultdict(set)
    groups = defaultdict(list)
    for r in data:
        d,n = r['dataset'],int(r['n'])
        m = r.get('method') or r['index']+' / '+r['policy']
        key = d,n,int(r.get('seed',4107)),int(r['query'])
        if m in seen[key]:
            raise ValueError('Duplicate observation')
        seen[key].add(m)
        groups[d,n,m].append(r)
    methods = next(iter(seen.values()))
    if set(seen)!=expected or len(methods)!={1:4,2:30,3:5}[version] or any(v!=methods for v in seen.values()):
        raise ValueError('Unexpected tiers, policies, seeds or trial count')
    out = [f'# H{version:03} tier results'+(' | local digits pilot' if small else ' | full run'),
           '',f'{len(data):,} evaluations. Each row pools {100*len(seeds)} paired trials per method.',
           '', 'Times are milliseconds. Read, update and paired total are medians. P95 is the read time. Recall measures overlap with the dense top ten. L1 is mean vote error. A dash means the index does not expose its scan count.',
           '', 'Archive SHA-256 `'+hashlib.sha256(path.read_bytes()).hexdigest()+'`']
    for dataset, ns in sizes.items():
        for size in ns:
            out.extend(['',f'## {dataset} | {size:,} records','',
              '| Policy | Accuracy % | Recall % | Worst recall % | Scanned % | L1 | Read | Update | Total | P95 | Speedup |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
            def mixed(r):
                return float(r['mixed_ms']) if version>1 else float(r['read_ms'])+float(r['update_us'])/1000
            base = 'dense / scan' if version==2 else 'dense'
            ref = st.median(map(mixed,groups[dataset,size,base]))
            for m in sorted(methods,key=lambda x:(x!=base,x)):
                rows = groups[dataset,size,m]
                def col(k):
                    return [float(r[k]) for r in rows]
                scan = '–' if not rows[0]['scanned'] else f"{100*st.mean(col('scanned')):.2f}"
                read = col('read_ms')
                update = st.median(col('update_ms')) if version>1 else st.median(col('update_us'))/1000
                total = st.median(map(mixed,rows))
                p95 = st.quantiles(read,n=100,method='inclusive')[94]
                out.append(f"| {m} | {100*st.mean(col('accuracy')):.2f} | {100*st.mean(col('recall')):.2f} | {100*min(col('recall')):.0f} | {scan} | {st.mean(col('l1')):.4g} | {st.median(read):.4f} | {update:.4f} | {total:.4f} | {p95:.4f} | {ref/total:.2f}× |")
    return '\n'.join(out)+'\n'


if __name__ == '__main__':
    Path(sys.argv[2]).write_text(render(Path(sys.argv[1])),encoding='utf-8')
