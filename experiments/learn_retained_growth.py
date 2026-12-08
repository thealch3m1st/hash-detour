"""Supervise four-bridge growth choices with counterfactual state evolutions."""
import json
from statistics import median
from time import perf_counter

import numpy as np

from learn_bridge_growth_path import SPAN, inputs
from predict_bridge_rank import STATES, STEPS, TOL, core, cross, dense_targets, evolve, features, initial, pack, schedule

# These templates allocate the same four-bridge error-angle budget in different orders.
patterns={'even':[1,1,1,1],'early':[4,3,2,1],'late':[1,2,3,4],
          'middle':[1,3,3,1],'ends':[3,1,1,3]}
for i in range(SPAN):
    patterns[f'focus {i+1}']=[4 if t==i else 1 for t in range(SPAN)]
names=list(patterns)
weights=np.asarray(list(patterns.values()),float)
angles=SPAN*np.arcsin(np.sqrt(TOL))*weights/weights.sum(axis=1,keepdims=True)
limits=np.sin(angles)**2


def read_state(state,gates,t):
    left,right,s=state
    g=gates[t]
    return evolve(left,g[3]),evolve(right,g[4]),s


def describe(state,gates,t):
    # Include state only at this decision point and the next four declared gates.
    f=features(gates[t],t,gates[:t],*state,2)
    return inputs(f,gates,t,1)


def branch(at_first,gates,t,action):
    state=at_first
    ranks,losses=[],[]
    for j,limit in enumerate(limits[action]):
        if j:
            state=read_state(state,gates,t+j)
        left,right,_=state
        pair,theta,phi,_,_=gates[t+j]
        ql,qr,m=core(*cross(left,right,*pair,theta,phi))
        u,s,vh=np.linalg.svd(m,full_matrices=False)
        norm=np.dot(s,s)
        k=int(np.searchsorted(np.cumsum(s*s),norm*(1-limit)))+1
        loss=max(0.,1-float(np.dot(s[:k],s[:k]))/norm)
        assert loss<=limit+1e-12
        state=pack(ql,qr,u,s,vh,k)
        ranks.append(k)
        losses.append(loss)
    return state,ranks,losses


class Selector:
    def __init__(self,x,costs):
        self.mu=x.mean(0)
        self.scale=np.maximum(x.std(0),1e-5)
        rng=np.random.default_rng(81241)
        self.weights=rng.normal(size=(len(self.mu),128))/np.sqrt(len(self.mu))
        self.bias=rng.normal(0,.6,128)
        a=self.design(x)
        # Relative term-bridge cost removes the common difficulty of each window.
        self.fit=np.linalg.solve(a.T@a+.1*np.eye(a.shape[1]),a.T@(costs-costs[:,[0]]))
    def design(self,x):
        z=np.clip((x-self.mu)/self.scale,-8,8)
        return np.concatenate([np.ones((*z.shape[:-1],1)),z,np.maximum(0,z@self.weights+self.bias)],axis=-1)
    def choose(self,x):
        return int(np.argmin(self.design(x)@self.fit))


def train():
    xs,ys=[],[]
    rng=np.random.default_rng(72031)
    for seed in range(10000,10160):
        gates=schedule(seed)
        for kind in STATES:
            state=initial(seed,kind)
            for t in range(0,STEPS,SPAN):
                entry=read_state(state,gates,t)
                xs.append(describe(entry,gates,t))
                candidates=[branch(entry,gates,t,i) for i in range(len(names))]
                ys.append([sum(r) for _,r,_ in candidates])
                state=candidates[rng.integers(len(names))][0]
    x,y=np.asarray(xs),np.asarray(ys)
    return Selector(x,y),int(np.argmin(y.mean(0)))


def rollout(gates,state,policy,model,constant):
    rs,ls,actions=[],[],[]
    for t in range(0,STEPS,SPAN):
        entry=read_state(state,gates,t)
        if policy=='local oracle':
            poss=[branch(entry,gates,t,i) for i in range(len(names))]
            action=min(range(len(poss)),key=lambda i:sum(poss[i][1]))
            state,r,l=poss[action]
        else:
            action=(model.choose(describe(entry,gates,t)) if policy=='learned' else
                    constant if policy=='trained constant' else 0)
            state,r,l=branch(entry,gates,t,action)
        rs+=r
        ls+=l
        actions.append(action)
    return state,rs,ls,actions


def run():
    start=perf_counter()
    model,constant=train()
    train_seconds=perf_counter()-start
    outcomes={p:[] for p in ('even','trained constant','learned','local oracle')}
    example=None
    for seed in range(30000,30048):
        gates=schedule(seed)
        for kind in STATES:
            target=dense_targets(seed,kind)
            first=initial(seed,kind)
            trial={}
            for p in np.roll(list(outcomes),seed%len(outcomes)):
                times=[]
                for _ in range(1 if p=='local oracle' else 3):
                    start=perf_counter()
                    (left,right,_),rs,ls,sel=rollout(gates,first,p,model,constant)
                    actual=(right@left.T).reshape(-1)
                    times.append(perf_counter()-start)
                f=float(abs(np.vdot(actual,target))**2/np.vdot(target,target).real/np.vdot(actual,actual).real)
                error_angle=sum(np.arcsin(np.sqrt(ls)))
                assert error_angle<=STEPS*np.arcsin(np.sqrt(TOL))+1e-9
                assert f>=np.cos(error_angle)**2-1e-10
                row=dict(ranks=rs,term_bridges=sum(rs),max_loss=max(ls),fidelity=f,
                         ms=1000*median(times),paths=[names[a] for a in sel])
                outcomes[p].append(row)
                trial[p]=row
            saved=trial['even']['term_bridges']-trial['learned']['term_bridges']
            if example is None or saved>example['saved_term_bridges']:
                example=dict(seed=seed,preparation=kind,saved_term_bridges=saved,policies=trial)
    scores={}
    for p,rows in outcomes.items():
        rank=np.array([r['ranks'] for r in rows])
        scores[p]=dict(mean_rank=float(rank.mean()),average_peak_rank=float(rank.max(1).mean()),
                       min_fidelity=min(r['fidelity'] for r in rows),mean_fidelity=np.mean([r['fidelity'] for r in rows]),
                       max_single_bridge_loss=max(r['max_loss'] for r in rows),median_ms=median(r['ms'] for r in rows),
                       chosen_paths={n:sum(r['paths'].count(n) for r in rows) for n in names})
    def interval(base):
        delta=np.array([r['term_bridges']-u['term_bridges']
                        for r,u in zip(outcomes[base],outcomes['learned'])]).reshape(48,3).mean(1)/STEPS
        bootstrap=np.random.default_rng(7811).choice(delta,(3000,48)).mean(1)
        return np.quantile(bootstrap,[.025,.975]).tolist()
    return dict(train_schedules=160,test_schedules=48,preparations=STATES,span=SPAN,
                train_seconds=train_seconds,training_windows=160*3*2,counterfactuals_per_window=len(names),
                templates=patterns,trained_constant=names[constant],worst_case_fidelity_floor=np.cos(STEPS*np.arcsin(np.sqrt(TOL)))**2,
                results=scores,saved_mean_rank_ci_vs_even=interval('even'),
                saved_mean_rank_ci_vs_constant=interval('trained constant'),most_saved_example=example)


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
