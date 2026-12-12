"""Anonymous, paired counts for relative and absolute budgets on the same events."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean

BUDGET=.001
LEVELS=('med','raw','switch','line','pooled','all_margin','all_weak')
GROUPS=('hold_ind','n5a','cross_conflict','cross_nogold','cross_aligned','stress','all')


def paired(rows,arm):
    events=[]
    for r in rows:
        if not r['valid']:
            continue
        a=arm if arm!='primary' else ('D' if r['phase']=='0' else 'D2')
        m=r['arms'][a]
        events.append(((r['phase'],r['index']),m))
    if not events:
        return dict(n=len(rows),valid=0,passed=False)
    def values(name):
        return [m['absolute_'+name] for _,m in events]
    def over(x,y):
        return sum(a-b>BUDGET for a,b in zip(x,y,strict=True))
    cert=[m for _,m in events if m['branch']['certifiable']]
    bs=[m['branch']['floor'] for m in cert]
    med=values('med')
    data=[m for _,m in events]
    out=dict(n=len(rows),valid=len(data),certifiable=len(cert),sources=len({i for i,_ in events}),
        triggers=sum(m['trigger'] for m in data),same_med=sum(m['same_med'] for m in data),
        relative={k:over(values(k),med) for k in LEVELS},
        absolute={k:sum(a>BUDGET for a in values(k)) for k in LEVELS},
        branch_relative=over(bs,[m['absolute_med'] for m in cert]),
        branch_absolute=sum(a>BUDGET for a in bs),
        branch_trigger_absolute=sum(m['trigger'] and m['branch']['floor']>BUDGET for m in cert),
        winner_changes=sum(m['winner_changes'] for m in data),ties=sum(m['changed_ties'] for m in data),
        positions=sum(m['positions'] for m in data),disagreements=sum(m['changed'] for m in data),
        max_line_shortfall=max(m['line_margin_shortfall'] for m in data),
        max_replay_error=max(m['replay_error'] for m in data))
    improved=[]
    for name in ('switch','line'):
        def status(m,k):
            return m['absolute_'+k]-m['absolute_med']<=BUDGET
        won=[i for i,m in events if status(m,'pooled') and not status(m,name)]
        lost=[i for i,m in events if not status(m,'pooled') and status(m,name)]
        diff=[m['absolute_pooled']-m['absolute_'+name] for m in data]
        improved.append(set(won))
        out['vs_'+name]=dict(new=len(won),lost=len(lost),new_sources=len(set(won)),
            lost_sources=len(set(lost)),mean_difference=mean(diff),mean_lower=sum(d < -1e-12 for d in diff),
            mean_higher=sum(d > 1e-12 for d in diff),largest_difference=max(diff))
    out['shared_sources']=len(improved[0]&improved[1])
    out['passed']=bool(len(data)==len(rows) and out['shared_sources']>=2 and
                       not out['vs_line']['lost'] and not out['vs_switch']['lost'])
    return out


def summarize(root):
    receipt=json.loads((root/'exit.json').read_text())
    assert receipt['code']==0
    raw=json.loads((root/'result.json').read_text())
    events=raw['events']
    assert len({(r['phase'],r['index'],r['role'],r['ordinal']) for r in events})==len(events)==50
    assert not raw['generations']
    assert Counter(r['role'].split('_overlap')[0] for r in events)==dict(hold_ind=10,n5a=10,
        cross_conflict=7,cross_nogold=22,cross_aligned=1)
    groups={}
    for phase,arms in [('0',('D','N','A1','mdu')),('1',('D2','N2','mdu')),('both',('primary','mdu'))]:
        rows=[r for r in events if phase=='both' or r['phase']==phase]
        def subset(k):
            if k=='all':
                return rows
            if k=='stress':
                return [r for r in rows if r['role']!='hold_ind']
            return [r for r in rows if r['role'].split('_overlap')[0]==k]
        groups[phase]={a:{k:paired(subset(k),a) for k in GROUPS} for a in arms}
    result=groups['both']['primary']['stress']
    return dict(**raw,resource=receipt,groups=groups,passed=result['passed'],
                definition='primary = D in panel 0 and D2 in panel 1. stress = corrected N5a plus all cross-image rows.')


if __name__=='__main__':
    print(json.dumps(summarize(Path.cwd()),indent=2,allow_nan=False))
