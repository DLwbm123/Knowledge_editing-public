"""Tests independent of private data, including the exact KKT solution."""
import itertools
import numpy as np
from experiments.med_scope_subspace_v1.write_repair import Metric, measurement, minimum, screening


def test_geometry_and_single_row():
    rng=np.random.default_rng(1512)
    f=rng.normal(size=(5,31))
    h=Metric(f,.003,.1)
    mat=np.eye(31)*.003+.1*np.einsum('ji,jk->ik',f,f)
    g=rng.normal(size=31)
    x=np.linalg.solve(mat,g)
    assert np.allclose(x,h.inverse(g),rtol=1.e-10)
    v=.2*g
    q=measurement(.0012,.0004,g,v,h)
    assert q['hard'] and q['viable'] and q['cap']==.0004
    oracle=-q['excess']*x/(g@x)
    scalar=-q['scalar_fraction']*v
    assert np.isclose(q['cost_ratio'],(h.norm(oracle)/h.norm(scalar))**2)
    result=minimum(h,g[None,:],np.array([-q['excess']]),h.norm(v))
    assert result.status=='optimal' and np.allclose(result.step,oracle,atol=1.e-11)
    assert np.isclose(h.norm(result.step),q['lower'])
    assert measurement(.0002,.0001,-g,v,h)['scalar_fraction'] is None


def test_active_solution_independent_bruteforce():
    rng=np.random.default_rng(674)
    for rep in range(25):
        f=rng.normal(size=(4,12))
        metric=Metric(f,.3,.1)
        dense=.3*np.eye(12)+.1*np.einsum('ji,jk->ik',f,f)
        a=rng.normal(size=(7,12))
        if rep%2:
            a[-1]=a[0]
        feasible=rng.normal(size=12)
        b=a@feasible+rng.uniform(0.,.15,size=7)
        out=minimum(metric,a,b,1.01*metric.norm(feasible))
        candidates=[np.zeros(12)] if np.all(b>=0.) else []
        for size in range(1,len(a)+1):
            for idx in itertools.combinations(range(len(a)),size):
                ids=list(idx)
                n=a[ids]
                if np.linalg.matrix_rank(n)<len(ids):
                    continue
                z=np.linalg.solve(dense,n.T)
                dual=np.linalg.solve(n@z,-b[ids])
                y=-z@dual
                if np.all(dual>=-1.e-9) and np.max(a@y-b)<=1.e-8:
                    candidates.append(y)
        assert candidates and out.status in ('optimal','zero')
        assert np.allclose(out.step,candidates[0],atol=1.e-7)


def test_violation_and_stop_gate():
    h=Metric(np.zeros((1,2)),1.,.1)
    v=np.array([1.,0.])
    low=measurement(.0001+1.e-10,.0001,v,v,h)
    assert not low['trigger']
    soft=measurement(.0001,-.0001,v,v,h)
    assert soft['cap']==0 and soft['trigger'] and not soft['hard'] and soft['viable']
    degenerate=measurement(.001,.002,np.zeros_like(v),v,h)
    assert degenerate['trigger'] and not degenerate['viable']
    rows=[dict(index=0,questions=[soft,low]),dict(index=9,questions=[soft]),
          dict(index=13,questions=[soft,degenerate])]
    assert screening(rows)['advance'] is False
    rows.append(dict(index=14,questions=[soft]))
    assert screening(rows)['advance'] is True
    assert minimum(h,np.eye(2),np.array([-2.,0.]),1.).status=='lower_bound'
    assert minimum(h,np.eye(2),np.array([-.8,-.8]),1.).status=='radius'
    assert minimum(h,np.array([v,-v]),np.array([-.1,-.1]),1.).step is None
    assert minimum(h,np.zeros((1,2)),np.array([-.1]),1.).status=='zero_normal'
    assert np.all(minimum(h,np.eye(2),np.zeros(2),1.).step==0.)


def test_margins_ignore_unlabelled_and_track_changing_competitors():
    import torch
    from experiments.med_scope_subspace_v1.write_repair_measure import margins
    class Hook:
        def set_teacher_routing(self, labels):
            assert labels[0].tolist()==[-100,-100,1,2]
    class RT:
        eos=2
        scores=torch.tensor([[[7.,1.,0.],[2.,5.,1.],[1.,3.,8.],[30.,0.,0.]]],
                            requires_grad=True)
        def forward(self, batch):
            return self.scores
    batch={'labels':torch.tensor([[-100,-100,1,2]])}
    rt=RT()
    gap=margins(rt,Hook(),batch)
    assert gap.tolist()==[3.,5.]
    grad=torch.autograd.grad(gap.sum(),rt.scores)[0].squeeze(0)
    assert grad.tolist()==[[0.,0.,0.],[-1.,1.,0.],[0.,-1.,1.],[0.,0.,0.]]
    with torch.no_grad():
        rt.scores[0,1,2]=6.
    assert margins(rt,Hook(),batch).tolist()==[-1.,5.]


def test_grid_and_direction_with_nonlinear_locality():
    """A quadratic KL-like constraint where equal scalar shrink loses a second coordinate."""
    from types import SimpleNamespace
    from experiments.med_scope_subspace_v1.write_repair_correct import (
        search, linear_limits, direction_stats)

    class Toy:
        metric=Metric(np.zeros((1,2)),1.,.1)
        v=np.ones(2)
        radius=np.sqrt(2.)
        gradient_count=forward_count=1

        def __init__(self):
            self.case=SimpleNamespace(back=dict(budget_backwards=0),
                                      put=lambda a: None,rt=SimpleNamespace(forwards=0,generations=0))

        def place(self,*,alpha=None,step=None):
            return ((alpha-1.)*self.v if step is None else step).astype(np.float32).astype(float)

        def linearize(self,point):
            self.case.rt.forwards+=1
            self.case.back['budget_backwards']+=1
            x=1.+point[0]
            jac=np.array([[2.*x,0.]])
            return jac,linear_limits(np.array([x*x-.36]),jac,point)

        def check(self,point):
            self.case.rt.forwards+=1
            return dict(passed=bool((1.+point[0])**2<=.36+1.e-9),
                        **direction_stats(point,self.v,self.metric))

        def confirm(self):
            self.case.rt.generations+=6
            return [True]*6,[]

    b,_=search(Toy(),'B')
    c,_=search(Toy(),'C')
    assert b['accepted'] and c['accepted']
    assert b['trials'][-1]['alpha']==38./64
    assert 1<len(c['trials'])<=16
    assert c['trials'][-1]['orthogonal']>.1
    assert c['trials'][-1]['movement'] < b['trials'][-1]['movement']
    assert b['backwards']==0 and c['backwards']==len(c['trials'])


def test_four_core_coordinate_roundtrip():
    import torch
    from types import SimpleNamespace
    from experiments.med_scope_subspace_v1.write_repair_correct import Problem
    rng=np.random.default_rng(312)
    p=Problem.__new__(Problem)
    p.anchor=[torch.tensor(rng.normal(size=(2,n))).float().double() for n in range(1,5)]
    p.origin=[t.add(.07).float().double() for t in p.anchor]
    scales=[float(t.norm()) for t in p.anchor]
    params=[t.float() for t in p.anchor]
    def point():
        return torch.cat([(t.double()-a).flatten()/s for a,t,s in zip(p.anchor,params,scales)])
    p.case=SimpleNamespace(guard=SimpleNamespace(params=params,scales=scales,point=point))
    p.v=np.concatenate([((v-a)/s).flatten().numpy() for v,a,s in zip(p.origin,p.anchor,scales)])
    assert np.array_equal(p.place(alpha=1.),np.zeros_like(p.v))
    assert np.array_equal(p.place(alpha=0.),-p.v)
    assert np.array_equal(p.place(alpha=.5),p.place(step=-.5*p.v))
    assert np.allclose(p.place(step=p.v*.1),p.v*.1,atol=1.e-7)


def test_gate_replay_and_no_fallback_advantage():
    """Synthetic trigger labels on published cases. No new model outputs."""
    from pathlib import Path
    import json
    from experiments.med_scope_subspace_v1.write_repair_summary import IDS, REG, report
    root=Path(__file__).resolve().parents[3]
    old=json.loads((root/'reports/med_scope_subspace_v1_20261128/MDU_TASK_CONE20_RESULTS.json').read_bytes())
    metric=Metric(np.zeros((1,2)),1.,.1)
    v=np.array([1.,0.])
    def fixture(active):
        rows,training=[],[]
        for i in IDS:
            n=2 if i==8 else 1
            q=measurement(.001 if i in active else .0001,.0002,v,v,metric)
            values={}
            trace=[]
            for f in old['fit'][i]:
                values[f['arm']]=dict(old=f['terminal'],bound_error=0.,new=[q[f['arm'].lower()]]*n)
                trace.append(dict(arm=f['arm'],attempted=len(f['windows']),
                                  accepted=sum(a['passed'] for a in f['windows'])))
            training.append(dict(index=i,prefix=[dict(tokens=4,teacher=0,ok=True)]*n,fit=trace))
            rows.append(dict(index=i,questions=[q]*n,radius=1.,verified=values,min_margins=[2.]*6))
        gate=screening(rows)
        return dict(prereg=REG,training=training,measurements=dict(rows=rows,**gate),
                    runtime=dict(reason='completed' if gate['advance'] else 'stop_training_gate'))
    result=report(fixture([0,9]),old)
    assert not result['gate']['advance'] and result['decision']['status']=='STOP_SUPPORT'
    assert result['totals']['A']['joint']==5
    assert result['pairs']['A-BV']['locality']['lost_med']==2
    assert result['pairs']['A-BV']['locality']['new_over']==7
    assert result['pairs']['A-BV']['locality']['loss']==5
    assert result['pairs']['A-mdu']['all']['loss']==12
    data=fixture([0,4])
    data['choices']=[]
    data['aux']=[]
    data['main']=[]
    labels=['cross_conflict']*5+['cross_aligned']*8+['cross_nogold']*5
    for i in IDS:
        status='grid_exhausted' if i in [0,4] else 'no_trigger'
        c={}
        for arm in ('B','C'):
            trials=[]
            if i in [0,4]:
                if arm=='B':
                    trials.append(dict(attempt=1,alpha=1.,values=[0.]*11+[.001],max_excess=.0008,
                                       gap=0.,radius_ratio=0.,passed=False))
                else:
                    trials.append(dict(attempt=1,local='radius'))
            c[arm]=dict(accepted=False,status=status if arm=='B' or not trials else 'radius',
                        trials=trials,forwards=0,backwards=0)
        data['choices'].append(dict(index=i,arms=c))
        for j,role in enumerate(['blur','contrast','crop','noise']+[labels.pop() for _ in range(3)]):
            data['aux'].append(dict(index=i,number=j,role=role,
                 arms={k:dict(hit=True,cap=False,target=True) for k in ('BV','A','B','C')}))
    result=report(data,old)
    assert not result['decision']['proceed'] and not result['directions']
    assert result['pairs']['C-B']['probe']['gain']==0
    assert not result['decision']['criteria']['all_corrections']
    # Exercise a candidate path and fixed ratios with publicly released
    # outcomes standing in for the two new arms. These are unit-test fixtures.
    for rec in data['choices'][:2]:
        for a in ('B','C'):
            w=rec['arms'][a]
            if a=='C':
                w['trials'].clear()
            row=dict(attempt=len(w['trials'])+1,passed=True,greedy_hits=6,gap=0.,
                     values=[0.]*12,max_excess=-.0002,radius_ratio=.1,
                     movement=.05,orthogonal=.01 if a=='C' else 0.)
            if a=='B':
                row['alpha']=63./64
            w['trials'].append(row)
            w.update(accepted=True,status='accepted')
    for row in old['events']:
        if row['index'] in (0,4):
            data['main'].append(dict(index=row['index'],number=row['number'],role=row['role'],
                                     arms={'B':row['arms']['BV'],'C':row['arms']['U']}))
    result=report(data,old)
    assert result['directions']==[1,5]
    assert result['pairs']['C-B']['probe']['gain']==3
    assert result['pairs']['C-B']['locality']['new_over']==7
    assert result['pairs']['C-B']['joint_repairs']==[]
    assert not result['decision']['proceed']


def test_strict_failure_on_incomplete_path_and_separate_kl():
    from experiments.med_scope_subspace_v1.write_repair_eval import main_metrics
    raw=dict(tokens=[6,2],answer='one',eos=True)
    previous=dict(med=dict(kl=None,same=False))
    censored=main_metrics(raw,dict(base_tokens=[4]*1024),'new_same',previous,{},None)
    assert censored['delta'] is None and not censored['passes']
    med=dict(med=dict(kl=0.,same=True))
    kept=main_metrics(raw,dict(base_tokens=[6,2]),'new_cross',med,{},.001)
    assert kept['same'] and kept['passes']
    shifted=main_metrics(raw,dict(base_tokens=[6,2]),'new_cross',med,{},.0010000001)
    assert shifted['same'] and not shifted['passes']
