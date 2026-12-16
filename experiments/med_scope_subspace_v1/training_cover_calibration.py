"""Training-only outer folds. Scores are read from OTHER source images only."""
from .training_cover_data import GRID, BUDGET

PARTS = ('style', 'topic', 'both')


def deviation(seen, hidden):
    assert set(hidden) == set(PARTS) and all(hidden.values())
    return {k:max(0., max(events)-seen) for k,events in hidden.items()}


def pick_scale(tables, omit, kind):
    assert len(tables) == 8 and 0 <= omit < 8 and kind in ('P','S')
    subset = [t for j,t in enumerate(tables) if j != omit]
    out, selected = [], None
    for k,t in enumerate(GRID):
        name = kind+str(k)
        rows = [fold[name] for image in subset for fold in image]
        valid = [row for row in rows if row['ok']]
        gaps = {role:max((r['gaps'][role] for r in valid), default=None) for role in PARTS}
        penalty = max(gaps.values()) if valid else None
        late = sum(not r['internal_hit'] for r in valid)
        damage = sum(not r['intact'] for r in valid)
        excess = sum(r['over'] for r in valid)
        admissible = (len(valid) == len(rows) and late == damage == excess == 0 and
                      t + penalty <= BUDGET)
        out.append(dict(t=t, n=len(rows), feasible=len(valid), lost=late, damage=damage,
                        excess=excess, gaps=gaps, slack=penalty, admitted=admissible))
        if admissible and selected is None:
            selected = k
    return dict(selected=selected, trials=out)


def calibrate(tables):
    return [{k:pick_scale(tables,i,k) for k in ('P','S')} for i in range(8)]
