"""Learn a cost-sensitive choice of a whole four-bridge capacity path."""
import itertools
import json
from statistics import median
from time import perf_counter

import numpy as np

from predict_bridge_rank import (
    Predictor, SIZE, STATES, STEPS, TOL, core, cross, dataset, dense_targets, evolve, features,
    guarded, initial, needed, pack, schedule,
)

LEVELS=np.array([1,2,4,8,16,32,64])
SPAN=4
SLOT_BYTES=2*SIZE*np.dtype(np.complex128).itemsize+np.dtype(float).itemsize
GROW_COST=8.   # capacity-slot-bridges equivalent to one allocation
MISS_COST=8.   # additional charge for an unplanned allocation after solving


def level(k):
    return int(LEVELS[np.searchsorted(LEVELS,k)])


def inputs(state,gates,t,capacity):
    # The circuit schedule is known. No subsequent states enter this vector.
    out=[*state,np.log2(capacity)]
    for j in range(t+1,t+SPAN):
        if j>=len(gates):
            out.extend([0]*8)
        else:
            pair,theta,phi,la,_=gates[j]
            out.extend([1,*pair,np.sin(phi),np.cos(2*theta),bool(la),
                        pair==gates[t][0],pair==gates[j-1][0]])
    return np.array(out)


def cost(paths,capacity,ranks):
    # Rank is observed only by the teacher. Mirror reservation and emergency
    # growth order exactly, including a possible double allocation at one bridge.
    allocated=np.full(len(paths),capacity)
    total=np.zeros(len(paths))
    for t,r in enumerate(ranks):
        proposed=np.maximum(allocated,paths[:,t])
        actual=np.maximum(proposed,level(r))
        total+=actual+GROW_COST*((proposed>allocated).astype(int)+(actual>proposed))
        total+=MISS_COST*(actual>proposed)
        allocated=actual
    return total


class PathPolicy:
    """A shared random-feature representation with a cost head per complete action."""
    def __init__(self,span,flat=False):
        self.span=span
        self.paths=(np.repeat(LEVELS[:,None],span,axis=1) if flat else
                    np.array(list(itertools.combinations_with_replacement(LEVELS,span))))
        self.minimum={cap:cost(self.paths,cap,[1]*span) for cap in LEVELS}

    def design(self,x):
        z=np.clip((x-self.center)/self.scale,-8,8)
        return np.concatenate((np.ones((*z.shape[:-1],1)),z,np.maximum(0,z@self.w+self.bias)),axis=-1)

    def fit(self,rows):
        x,y=[],[]
        for i in range(0,len(rows),STEPS):
            trace=rows[i:i+STEPS]
            gates=schedule(trace[0][2])
            for t in range(STEPS-self.span+1):
                r=[a[1] for a in trace[t:t+self.span]]
                floor=level(max([1]+[a[1] for a in trace[:t]]))
                caps=LEVELS[LEVELS>=floor]
                # Include states reached by conservative earlier reservations.
                for cap in caps:
                    x.append(inputs(trace[t][0],gates,t,cap))
                    values=cost(self.paths,cap,r)
                    y.append(values-self.minimum[cap])
        x=np.asarray(x)
        y=np.asarray(y)
        self.center=x.mean(0)
        self.scale=np.maximum(x.std(0),1e-5)
        rng=np.random.default_rng(7281)
        self.w=rng.normal(size=(x.shape[1],128))/np.sqrt(x.shape[1])
        self.bias=rng.normal(0,.7,128)
        a=self.design(x)
        self.coef=np.linalg.solve(a.T@a+.1*np.eye(a.shape[1]),a.T@y)

    def choose(self,x,capacity):
        values=self.minimum[capacity]+self.design(x)@self.coef
        action=int(np.argmin(np.where(self.paths[:,0]>=capacity,values,np.inf)))
        return self.paths[action]


class FactorBuffer:
    def __init__(self,first):
        self.capacity=0
        self.reserve(1)
        self.store(first)

    def reserve(self,k):
        if k<=self.capacity:
            return False
        self.capacity=k
        # Callers have read the old factors before reserving output space.
        self.left=np.empty((SIZE,k),complex,order='F')
        self.right=np.empty((SIZE,k),complex,order='F')
        self.weights=np.empty(k)
        return True

    def store(self,packed):
        l,r,s=packed
        k=len(s)
        assert k<=self.capacity
        self.left[:,:k]=l
        self.right[:,:k]=r
        self.weights[:k]=s
        self.active=k

    def read(self):
        k=self.active
        return self.left[:,:k],self.right[:,:k],self.weights[:k]


def solve(seed,kind,policy,models,gates):
    pool=FactorBuffer(initial(seed,kind))
    decisions=[]
    trace=[]
    for t,g in enumerate(gates):
        pair,theta,phi,la,lb=g
        left,right,s=pool.read()
        left,right=evolve(left,la),evolve(right,lb)
        before=pool.capacity
        if policy in models and policy!='legacy rank':
            model=models[policy]
            if t%model.span==0:
                x=inputs(features(g,t,gates[:t],left,right,s,2),gates,t,before)
                plan=model.choose(x,before)
                decisions.append(plan.tolist())
            planned=int(plan[t%model.span])
        elif policy=='legacy rank':
            predicted=models[policy].predict(features(g,t,gates[:t],left,right,s,2))
            planned=level(int(predicted))
        elif policy=='max':
            planned=SIZE
        else:
            planned=before
        grew=int(pool.reserve(planned))
        ql,qr,m=core(*cross(left,right,*pair,theta,phi))
        if policy=='direct':
            u,sv,vh=np.linalg.svd(m,full_matrices=False)
            norm=float(np.dot(sv,sv))
            k=needed(sv,norm)
            packed=pack(ql,qr,u,sv,vh,k)
            loss=max(0.,1-np.dot(sv[:k],sv[:k])/norm)
            tries=0
        else:
            packed,loss,tries=guarded(ql,qr,m,pool.capacity)
        emergency=int(pool.reserve(level(len(packed[2]))))
        pool.store(packed)
        assert loss<=TOL+1e-12
        trace.append(dict(rank=pool.active,capacity=pool.capacity,planned=planned,
                          grows=grew+emergency,miss=emergency,retries=tries,loss=float(loss)))
    left,right,_=pool.read()
    return (right@left.T).reshape(-1),trace,decisions


def report(rows):
    runs=[r['trace'] for r in rows]
    steps=[s for run in runs for s in run]
    capacity=sum(s['capacity'] for s in steps)
    grows=sum(s['grows'] for s in steps)
    miss=sum(s['miss'] for s in steps)
    plans=[p for r in rows for p in r['plans']]
    return dict(resizes=grows,unplanned=miss,guard_retries=sum(s['retries'] for s in steps),
                mean_active=np.mean([s['rank'] for s in steps]),mean_capacity=capacity/len(steps),
                mean_peak_capacity=np.mean([max(s['capacity'] for s in run) for run in runs]),
                score_per_bridge=(capacity+GROW_COST*grows+MISS_COST*miss)/len(steps),
                median_ms=median(r['ms'] for r in rows),total_ms=sum(r['ms'] for r in rows),
                min_fidelity=min(r['fidelity'] for r in rows),max_discarded=max(s['loss'] for s in steps),
                total_plans=len(plans),nonconstant_plans=sum(len(set(p))>1 for p in plans))


def run():
    training=dataset(10000,160)
    models={'one':PathPolicy(1),'four flat':PathPolicy(4,flat=True),'four':PathPolicy(4)}
    for m in models.values():
        m.fit(training)
    models['legacy rank']=Predictor(np.stack([r[0] for r in training]),np.array([r[1] for r in training]))
    policies=['direct','reactive','legacy rank','one','four flat','four','max']
    runs={p:[] for p in policies}
    for seed in range(30000,30048):
        gates=schedule(seed)
        for j,kind in enumerate(STATES):
            target=dense_targets(seed,kind)
            for policy in np.roll(policies,(seed+j)%len(policies)):
                times=[]
                for _ in range(3):
                    start=perf_counter()
                    actual,trace,plans=solve(seed,kind,policy,models,gates)
                    times.append(perf_counter()-start)
                fidelity=float(abs(np.vdot(actual,target))**2/(np.vdot(actual,actual).real*np.vdot(target,target).real))
                assert fidelity>=np.cos(STEPS*np.arcsin(np.sqrt(TOL)))**2-1e-10
                runs[policy].append(dict(seed=seed,kind=kind,fidelity=fidelity,ms=1000*median(times),
                                         trace=trace,plans=plans))
    reports={p:report(rows) for p,rows in runs.items()}
    examples={}
    for kind in ('repeated','distinct','repeated with mixing','mixed'):
        seed=30000+('repeated','distinct','repeated with mixing','mixed').index(kind)
        examples[kind]={p:next(r for r in runs[p] if r['seed']==seed and r['kind']=='ring evolution')
                        for p in ('one','four')}
    # Paired intervals resample whole schedules to preserve correlations across preparations.
    def paired(p,q,key):
        delta=[]
        for k in range(0,len(runs[p]),len(STATES)):
            delta.append(report(runs[p][k:k+len(STATES)])[key]-report(runs[q][k:k+len(STATES)])[key])
        means=np.random.default_rng(66521).choice(delta,(3000,len(delta))).mean(1)
        return np.quantile(means,[.025,.975]).tolist()
    return dict(train_seed_start=10000,train_schedules=160,test_seed_start=30000,test_schedules=48,
                preparations=STATES,bridges=STEPS,path_span=SPAN,paths=len(models['four'].paths),
                slot_bytes=SLOT_BYTES,per_bridge_discarded_weight_limit=TOL,grow_cost=GROW_COST,
                emergency_cost=MISS_COST,policies=reports,example_paths=examples,
                four_minus_one_score_ci95=paired('four','one','score_per_bridge'))


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
