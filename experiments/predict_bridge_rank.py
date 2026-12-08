"""Predict a bridge's Schmidt rank and verify the discarded weight before committing a write."""
import json
from statistics import median
from time import perf_counter

import numpy as np

from compose_bridge_terms import cross, evolve, apply_pauli

SIZE = 64
STEPS = 8
TOL = 1e-4
KINDS = ('repeated','distinct','repeated with mixing','mixed')
STATES = ('ring evolution','tilted product','near basis')


def local_ops(rng):
    return [('z',(1<<i)|(1<<((i+1)%6)),rng.uniform(.15,1.0)) for i in range(6)] + [
        ('x',1<<i,rng.uniform(.15,1.0)) for i in range(6)]


def schedule(seed):
    rng=np.random.default_rng(seed)
    kind=KINDS[seed%4]
    endpoints=tuple(map(int,rng.integers(6,size=2)))
    stages=[]
    for t in range(STEPS):
        repeat=kind in ('repeated','repeated with mixing') or (kind=='mixed' and rng.random()<.5)
        if t and not repeat:
            other=tuple(map(int,rng.integers(6,size=2)))
            while other==endpoints:
                other=tuple(map(int,rng.integers(6,size=2)))
            endpoints=other
        mix=t>0 and (kind=='repeated with mixing' or (kind=='mixed' and rng.random()<.6))
        stages.append((endpoints,*rng.uniform([.12,.15],[1.35,1.35]),local_ops(rng) if mix else [],
                       local_ops(rng) if mix else []))
    return stages


def initial(seed,kind):
    rng=np.random.default_rng(seed*7+STATES.index(kind)+170000)
    out=[]
    for _ in range(2):
        if kind=='ring evolution':
            v=evolve(np.full((SIZE,1),1/8,complex),local_ops(rng)*2)
        else:
            v=np.ones(1,complex)
            for _ in range(6):
                angle=(rng.uniform(.001,.045) if kind=='near basis' else rng.uniform(.1,1.45))
                v=np.kron([np.cos(angle),np.exp(1j*rng.uniform(-np.pi,np.pi))*np.sin(angle)],v)
            v=v[:,None]
        out.append(v)
    return *out,np.ones(1)


def features(gate,t,history,left,right,s,detail):
    (a,b),theta,phi,ops,_=gate
    pairs=[g[0] for g in history]
    ent=abs(np.sin(phi)*np.sin(2*theta))
    x=[t+1,a,b,ent,np.sin(phi),np.cos(2*theta),int(bool(ops)),len(set(pairs)),
       int(bool(pairs) and pairs[-1]==(a,b)),pairs.count((a,b)),sum(bool(g[3]) for g in history)]
    if detail>=1:
        x += [np.log2(len(s)),len(s)/64]
    if detail==2:
        p=s*s
        x += [p[0],sum(p*p),-sum(p*np.log2(np.maximum(p,1e-300))),p[-1],
              np.searchsorted(np.cumsum(p),.99)+1,np.searchsorted(np.cumsum(p),.999)+1]
        # Per-Schmidt-vector Pauli expectations, evaluated on the incoming factors.
        # left contains the Schmidt weights; right's columns already have unit norm.
        for vectors,action in ((left/s,apply_pauli(left/s,1<<a,'z')),
                               (right,apply_pauli(right,1<<b,'x')),
                               (right,apply_pauli(right,1<<b,'z'))):
            diag=np.einsum('ij,ij->j',vectors.conj(),action).real
            x.extend((np.dot(p,diag),np.dot(p,diag**2)))
    return np.asarray(x)


def core(left,right):
    ql,rl=np.linalg.qr(left,mode='reduced')
    qr,rr=np.linalg.qr(right,mode='reduced')
    return ql,qr,rl@rr.T


def needed(s,total):
    # The norm is the one before truncation, including any unrepresented range.
    return int(np.searchsorted(np.cumsum(s*s),total*(1-TOL)))+1


def pack(ql,qr,u,s,vh,k):
    s=s[:k]/np.linalg.norm(s[:k])
    return (ql@u[:,:k])*s,qr@vh[:k].T,s


def optimal(ql,qr,m):
    u,s,vh=np.linalg.svd(m,full_matrices=False)
    k=needed(s,np.sum(s*s))
    return pack(ql,qr,u,s,vh,k),k


def dataset(first,count):
    rows=[]
    for seed in range(first,first+count):
        gates=schedule(seed)
        for kind in STATES:
            left,right,s=initial(seed,kind)
            for t,g in enumerate(gates):
                pair,theta,phi,la,lb=g
                left,right=evolve(left,la),evolve(right,lb)
                x=features(g,t,gates[:t],left,right,s,2)
                ql,qr,m=core(*cross(left,right,*pair,theta,phi))
                (left,right,s),k=optimal(ql,qr,m)
                rows.append((x,k,seed,kind,t))
    return rows


class Predictor:
    """Fixed random ReLU features with a fitted ridge readout for log2(rank)."""
    def __init__(self,x,y):
        self.center=x.mean(0)
        self.scale=np.maximum(x.std(0),1e-5)
        rng=np.random.default_rng(60821)
        self.weights=rng.normal(size=(x.shape[1],192))/np.sqrt(x.shape[1])
        self.bias=rng.normal(scale=.7,size=192)
        a=self.transform(x)
        penalty=.03*np.eye(a.shape[1])
        self.coef=np.linalg.solve(a.T@a+penalty,a.T@np.log2(y))
    def transform(self,x):
        z=np.clip((x-self.center)/self.scale,-8,8)
        return np.concatenate([np.ones((*z.shape[:-1],1)),z,np.maximum(z@self.weights+self.bias,0)],axis=-1)
    def predict(self,x):
        return np.rint(2**np.clip(self.transform(x)@self.coef,0,6)).astype(int)


def offline_metrics(y,p):
    return dict(exact=float(np.mean(y==p)),mean_absolute_error=float(np.mean(abs(y-p))),
                too_small=int(np.sum(p<y)),mean_predicted=float(p.mean()),mean_required=float(y.mean()))


# Fixed sketches are shared by all policies; they are independent of both train and test states.
rng=np.random.default_rng(71205)
sketch=rng.normal(size=(SIZE,SIZE))+1j*rng.normal(size=(SIZE,SIZE))


def guarded(ql,qr,m,proposal):
    d=min(m.shape)
    k=min(d,max(1,int(proposal)))
    total=float(np.vdot(m,m).real)
    expansions=0
    while True:
        width=min(d,k+3)
        if width==d:
            u,s,vh=np.linalg.svd(m,full_matrices=False)
        else:
            q=np.linalg.qr(m@sketch[:m.shape[1],:width],mode='reduced')[0]
            uu,s,vh=np.linalg.svd(q.conj().T@m,full_matrices=False)
            u=q@uu
        want=needed(s,total)
        if want<=k:
            loss=max(0.,1-float(np.sum(s[:want]**2))/total)
            assert loss<=TOL+1e-12
            return pack(ql,qr,u,s,vh,want),loss,expansions
        assert k<d
        k=min(d,max(k+1,int(np.ceil(k*1.5))))
        expansions+=1


def dense_targets(seed,kind):
    left,right,_=initial(seed,kind)
    state=(right@left.T).reshape(-1,1)
    for pair,theta,phi,la,lb in schedule(seed):
        a,b=pair
        z=(1<<a)|(1<<(6+b))
        state=evolve(state,la+[(k,m<<6,v) for k,m,v in lb]+[('z',z,theta),('x',1<<(6+b),phi),('z',z,-theta)])
    return state[:,0]


def rollout(seed,kind,gates,policy,models):
    left,right,s=initial(seed,kind)
    checks=[]
    for t,g in enumerate(gates):
        pair,theta,phi,la,lb=g
        left,right=evolve(left,la),evolve(right,lb)
        if policy=='previous rank':
            proposal=len(s)
        elif policy!='full SVD':
            name='gates + state' if policy=='unguarded state' else policy
            detail={'gates only':0,'gates + rank':1,'gates + state':2}[name]
            proposal=models[name].predict(features(g,t,gates[:t],left,right,s,detail))
        ql,qr,m=core(*cross(left,right,*pair,theta,phi))
        if policy=='full SVD':
            (left,right,s),_=optimal(ql,qr,m)
            checks.append((len(s),0.,0))
        elif policy=='unguarded state':
            # Optimistic ablation: give the proposed rank its best possible subspace.
            u,sv,vh=np.linalg.svd(m,full_matrices=False)
            k=min(int(proposal),np.count_nonzero(sv>1e-14*sv[0]))
            loss=float(np.dot(sv[k:],sv[k:])/np.dot(sv,sv))
            left,right,s=pack(ql,qr,u,sv,vh,k)
            checks.append((k,loss,0))
        else:
            (left,right,s),loss,extra=guarded(ql,qr,m,proposal)
            checks.append((len(s),loss,extra))
    return left,right,checks


def run():
    train=dataset(10000,160)
    test=dataset(30000,48)
    tx=np.stack([r[0] for r in train])
    ty=np.array([r[1] for r in train])
    x=np.stack([r[0] for r in test])
    y=np.array([r[1] for r in test])
    prev=np.rint(2**x[:,11]).astype(int)
    metrics={'previous rank':offline_metrics(y,prev)}
    predictions={'previous rank':prev}
    models={}
    for name,size in [('gates only',11),('gates + rank',13),('gates + state',tx.shape[1])]:
        model=Predictor(tx[:,:size],ty)
        p=model.predict(x[:,:size])
        models[name]=model
        predictions[name]=p
        metrics[name]=offline_metrics(y,p)
    # Paired control: identical gate history, and equal incoming ranks across preparations.
    groups={}
    for j,(_,k,seed,kind,t) in enumerate(test):
        groups.setdefault((seed,t,prev[j]),[]).append(j)
    paired=[ids for ids in groups.values() if len(set(y[ids]))>1]
    selected=max(paired,key=lambda ids: (np.ptp(y[ids]),sum(y[ids]==predictions['gates + state'][ids])))
    example=[dict(seed=test[i][2],preparation=test[i][3],bridge=test[i][4]+1,prior=int(prev[i]),
                  required=int(y[i]),predictions={k:int(p[i]) for k,p in predictions.items()}) for i in selected]
    ids=np.concatenate(paired)
    paired_metrics={k:offline_metrics(y[ids],p[ids]) for k,p in predictions.items()}
    # Estimate uncertainty with a paired bootstrap over whole held-out schedules.
    delta=abs(predictions['gates + rank']-y)-abs(predictions['gates + state']-y)
    blocks=delta.reshape(48,-1).mean(1)
    boot=np.random.default_rng(14012).choice(blocks,(3000,48)).mean(1)
    # Identical bridge and rank-one input with a known entangling/non-entangling pair.
    controlled=[]
    gate=((5,0),.64,.57,[],[])
    for prep in ('plus','basis'):
        vec=np.full((SIZE,1),1/8,complex)
        left=vec.copy()
        if prep=='basis':
            left.fill(0)
            left[0]=1
        f=features(gate,0,[],left,vec,np.ones(1),2)
        _,k=optimal(*core(*cross(left,vec,*gate[0],gate[1],gate[2])))
        controlled.append(dict(left_preparation=prep,needed=k,
                               gate_rank=int(models['gates + rank'].predict(f[:13])),
                               state=int(models['gates + state'].predict(f))))
    policies=['full SVD','previous rank',*models,'unguarded state']
    records={p:[] for p in policies}
    for seed in range(30000,30048):
        gates=schedule(seed)
        for j,kind in enumerate(STATES):
            target=dense_targets(seed,kind)
            for p in np.roll(policies,(seed+j)%len(policies)):
                durations=[]
                for _ in range(3):
                    start=perf_counter()
                    left,right,checks=rollout(seed,kind,gates,p,models)
                    durations.append(perf_counter()-start)
                elapsed=median(durations)
                actual=(right@left.T).reshape(-1)
                fidelity=float(abs(np.vdot(actual,target))**2/(np.vdot(actual,actual).real*np.vdot(target,target).real))
                if p!='unguarded state':
                    assert fidelity>=np.cos(STEPS*np.arcsin(np.sqrt(TOL)))**2-1e-10
                records[p].append((elapsed,fidelity,checks))
    runs={}
    for p,recs in records.items():
        times=[r[0] for r in recs]
        checks=np.array([c for _,_,cs in recs for c in cs])
        fs=[r[1] for r in recs]
        runs[p]=dict(all_seconds=sum(times),median_trace_ms=1000*median(times),min_final_fidelity=min(fs),
                     mean_final_fidelity=float(np.mean(fs)),mean_terms=float(checks[:,0].mean()))
        if p!='full SVD':
            runs[p].update(boundaries_expanded=int(sum(checks[:,2]>0)),expansion_attempts=int(sum(checks[:,2])),
                           max_discarded_weight=float(checks[:,1].max()),
                           boundaries_over_budget=int(sum(checks[:,1]>TOL+1e-12)))
    return dict(tolerance=TOL,bridges=STEPS,train_schedules=160,test_schedules=48,preparations=STATES,
                train_boundaries=len(train),test_boundaries=len(test),rank_metrics=metrics,
                mae_improvement_bootstrap_ci95=np.quantile(boot,[.025,.975]).tolist(),
                differing_same_rank_groups=len(paired),matched_metrics=paired_metrics,example=example,
                controlled_bridge=controlled,rollouts=runs)


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
