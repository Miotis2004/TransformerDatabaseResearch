"""H001: dynamic hub pilot. CPU, float64, fixed encoder, no model training."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import argparse, json, hashlib, platform, urllib.request, csv, zipfile, sys
from pathlib import Path
from time import perf_counter as clock
import numpy as np
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA

SEED=4107
K=10
BETA=32.
EPS=.02
LEAF=48
def get_data(name):
    if name=='digits':
        X,y=load_digits(return_X_y=True)
        return train_test_split(X,y,test_size=300,stratify=y,random_state=SEED)
    f=Path('mnist.npz')
    if not f.exists():
        print('Downloading MNIST (about 11 MB)...',flush=True)
        tmp=f.with_suffix('.part')
        with urllib.request.urlopen('https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz',timeout=90) as src:
            tmp.write_bytes(src.read())
        with np.load(tmp,allow_pickle=False) as z:
            assert z['x_train'].shape==(60000,28,28)
        tmp.replace(f)
    with np.load(f,allow_pickle=False) as z:
        return z['x_train'].reshape(60000,-1),z['x_test'].reshape(10000,-1),z['y_train'],z['y_test']

def top(ids,s):
    # Deterministic tie break even at the cutoff
    if len(ids)<=K: return ids[np.lexsort((ids,-s))]
    t=np.partition(s,-K)[-K]
    a=np.flatnonzero(s>t); b=np.flatnonzero(s==t)
    ix=np.r_[a,b[np.argsort(ids[b])[:K-len(a)]]]
    return ids[ix[np.lexsort((ids[ix],-s[ix]))]]

class Node:
    def __init__(self,ids):
        self.children=None
        if len(ids)>LEAF:
            self.axis=int(X[ids].var(0).argmax())
            s=X[ids,self.axis]; order=np.lexsort((ids,s)); ids=ids[order]
            m=len(ids)//2
            self.cut=(X[ids[m],self.axis],ids[m])
            self.children=(Node(ids[:m]),Node(ids[m:]))
        else: self.ids=ids
        self.refresh()
    def refresh(self):
        if self.children:
            a,b=self.children
            self.n=a.n+b.n; self.total=a.total+b.total
            self.lo=np.minimum(a.lo,b.lo); self.hi=np.maximum(a.hi,b.hi)
        else:
            z=X[self.ids]; self.n=len(z); self.total=z.sum(0)
            self.lo=z.min(0,initial=np.inf);self.hi=z.max(0,initial=-np.inf)
    def change(self,i,add):
        if self.children:
            j=int((X[i,self.axis],i)>=self.cut)
            self.children[j].change(i,add)
        elif add: self.ids=np.append(self.ids,i)
        else: self.ids=self.ids[self.ids!=i]
        self.refresh()
    def collect(self):
        if self.children:return np.concatenate([a.collect() for a in self.children])
        return self.ids
    def bound(self,q):
        # Unit keys: q.x = (||q||^2+1-||q-x||^2)/2
        diff=np.maximum(0,np.maximum(self.lo-q,q-self.hi))
        return min(1.,1.-.5*(diff@diff)+1e-12)
    def audit(self):
        ids=self.collect(); z=X[ids]
        assert len(ids)==self.n and np.allclose(self.total,z.sum(0),rtol=0,atol=1e-8)
        assert np.array_equal(self.lo,z.min(0,initial=np.inf)) and np.array_equal(self.hi,z.max(0,initial=-np.inf))
        if self.children:
            for c in self.children:c.audit()

def score(ids,q):
    s=np.einsum('ij,j->i',X[ids],q)
    w=np.exp(BETA*(s-1))
    return top(ids,s),np.bincount(Y[ids],weights=w,minlength=10)/w.sum()
def capped(q):
    t=root
    while t.children:
        t=max(t.children,key=lambda a:(a.total@q)/a.n if a.n else -np.inf)
    return (*score(t.ids,q),t.n,0.)
def search(q,budget=None):
    # Branch priority is mean similarity. Bound is independent of that heuristic.
    import heapq
    heap=[];serial=0
    def push(t):
        nonlocal serial
        if t.n:
            serial+=1
            heapq.heappush(heap,(-(t.total@q)/t.n,serial,t.bound(q),t))
    push(root);mass=0.;votes=np.zeros(10);seen=0
    best=np.empty(0,dtype=int);bs=np.empty(0);err=0.
    while heap:
        _,_,_,t=heapq.heappop(heap)
        if t.children:
            for c in t.children:push(c)
            continue
        ids=t.ids; seen+=len(ids)
        s=np.einsum('ij,j->i',X[ids],q);w=np.exp(BETA*(s-1))
        votes+=np.bincount(Y[ids],weights=w,minlength=10);mass+=w.sum()
        allids=np.concatenate((best,ids));ss=np.concatenate((bs,s))
        ix=np.lexsort((allids,-ss))[:K];best=allids[ix];bs=ss[ix]
        if budget is not None:
            if seen>=budget:break
        elif len(bs)==K and (not heap or max(x[2] for x in heap)<bs[-1]):
            upper=sum(x[3].n*np.exp(BETA*(x[2]-1)) for x in heap)
            err=2*upper/(mass+upper)
            if err<=EPS:break
    return best,votes/mass,seen,err

def run(name,n,queries):
    global root
    start=clock();root=Node(np.arange(n));build=clock()-start
    live=np.arange(n); upd=[];raw=[];records=[]
    rng=np.random.default_rng(SEED+n)
    for j,q in enumerate(Q[:queries]):
        pos=int(rng.integers(n));old=live[pos];new=n+j
        t=clock();live[pos]=new;raw.append((clock()-t)*1e6)
        t=clock();root.change(old,False);root.change(new,True);upd.append((clock()-t)*1e6)
        t=clock();ref,v=score(live,q);elapsed=clock()-t
        for label,fn in [('dense',None),('one_leaf',lambda:capped(q)),('budget10',lambda:search(q,.10*n)),('certified',lambda:search(q))]:
            if fn:
                t=clock();ids,u,count,bound=fn();duration=clock()-t
            else:ids,u,count,bound,duration=ref,v,n,0.,elapsed
            recall=len(set(ref)&set(ids))/K;error=float(abs(u-v).sum())
            if label=='certified':
                assert recall==1 and error<=bound+1e-10 and bound<=EPS
            records.append(dict(dataset=name,n=n,query=j,method=label,accuracy=int(u.argmax()==truth[j]),recall=recall,l1=error,scanned=count/n,read_ms=duration*1000,update_us=raw[-1]+(upd[-1] if fn else 0)))
    root.audit(); assert np.array_equal(np.sort(root.collect()),np.sort(live))
    for label in ('dense','one_leaf','budget10','certified'):
        a=[z for z in records if z['method']==label]
        row=dict(dataset=name,n=n,method=label,extra_build_s=build if label!='dense' else 0)
        for k in ('accuracy','recall','l1','scanned','read_ms','update_us'):
            x=[z[k] for z in a];row[k]=float(np.mean(x) if k in ('accuracy','recall','l1','scanned') else np.median(x))
        row['p95_ms']=float(np.percentile([z['read_ms'] for z in a],95))
        summary.append(row)
        print('%-7s %5d %-10s acc %.3f recall %.3f scanned %.3f read %.3f ms update %.1f us'%(name,n,label,row['accuracy'],row['recall'],row['scanned'],row['read_ms'],row['update_us']),flush=True)
    return records

def save():
    for file,rows in [('summary.csv',summary),('queries.csv',rows_all)]:
        with (out/file).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'run.json').write_text(json.dumps(meta,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for name in set(r['dataset'] for r in summary):
        fig,axs=plt.subplots(2,2,figsize=(11,8))
        for ax,key,title in zip(axs.flat,['accuracy','recall','read_ms','update_us'],['Digit accuracy','Dense top-10 recall','Median query (ms)','Median replacement (µs)']):
            for method in ('dense','one_leaf','budget10','certified'):
                a=[r for r in summary if r['dataset']==name and r['method']==method]
                ax.plot([r['n'] for r in a],[r[key] for r in a],'o-',label=method,alpha=.8)
            ax.set_xscale('log',base=2);ax.set_title(title);ax.grid(alpha=.2)
            if key in ('read_ms','update_us'):ax.set_yscale('log')
            else:ax.set_ylim(0,1.04)
            ax.set_xlabel('Active records')
        fig.legend(*axs.flat[0].get_legend_handles_labels(),loc='upper center',ncol=4)
        fig.tight_layout(rect=[0,0,1,.94]);fig.savefig(out/(name+'.png'),dpi=130);plt.close(fig)
    with zipfile.ZipFile('H001-results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in out.iterdir():
            if f.is_file():z.write(f,f.name)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--small',action='store_true');args=parser.parse_args()
    out=Path('results-small' if args.small else 'results-full');out.mkdir(exist_ok=True)
    summary=[];rows_all=[];meta=dict(seed=SEED,python=sys.version,numpy=np.__version__,sklearn=sklearn.__version__,cpu=platform.processor(),beta=BETA,eps=EPS,leaf=LEAF,completed=[],script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    for name,sizes in [('digits',[256,512,1024])]+([] if args.small else [('mnist',[1024,4096,16384,32768])]):
        x,q,y,t=get_data(name);rng=np.random.default_rng(SEED)
        ix=rng.permutation(len(x));iq=rng.permutation(len(q))[:100]
        x=x[ix].astype(float);Y=y[ix].astype(int);truth=t[iq]
        pca=PCA(n_components=32,random_state=SEED,svd_solver='randomized').fit(x[:sizes[0]])
        def unit(z):return z/np.linalg.norm(z,axis=1,keepdims=True)
        X=unit(pca.transform(x));Q=unit(pca.transform(q[iq].astype(float)))
        assert np.isfinite(X).all() and np.isfinite(Q).all()
        meta[name]=hashlib.sha256(x.tobytes()+Y.tobytes()+Q.tobytes()+truth.tobytes()).hexdigest()
        for n in sizes:
            rows_all.extend(run(name,n,100));meta['completed'].append([name,n])
        save()
    print('PASS: checks completed. Return H001-results.zip')
