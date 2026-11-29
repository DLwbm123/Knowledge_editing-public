"""Continue the 112 locked expansion experts from MED with the Stage 1 P4 recipe."""
import os
from pathlib import Path
import time

import torch

from .experiment import json_read, json_write, load_state, write_state
from .features import load_manifest
from .runtime import FrozenRuntime
from .s1_dense import digest
from .train_value import train


BETA = 1.35038


def main():
    layout = json_read('layout.json')
    if digest(layout['manifest']) != layout['manifest_digest']:
        raise ValueError('Expansion manifest differs from its locked digest')
    plan = load_manifest(layout['manifest'])
    schedules = {int(o): steps for o, steps in plan['independent_only_schedules'].items()}
    if len(schedules) != 112 or schedules.keys() & set(plan['stage1_owners']):
        raise ValueError('Expected 112 new, nonpilot experts')
    events = {r['id']: r for r in plan['rows']}
    for owner, steps in schedules.items():
        if len(steps) != 160:
            raise ValueError('Missing locked training steps')
        for step in steps:
            ids = [step['native'], *step['views'], *step['negatives']]
            if (any(events[i]['owner'] != owner for i in ids)
                    or any(events[i]['role'] != 'train_ind' or not events[i].get('base_tokens')
                           for i in step['negatives'])):
                raise ValueError('Invalid owner or independent Base-prefix binding')
    started = time.time()
    runtime = FrozenRuntime(Path.cwd(), json_read('config.json'))
    versions = [p._version for p in runtime.model.parameters()]
    weights = Path(layout.get('shared_weights','weights'))
    weights.mkdir(exist_ok=True)
    selected = sorted(schedules)
    if 'tail' in layout:
        tail = layout['tail']
        if not 1<=tail<len(selected):
            raise ValueError('Invalid full-bank tail size')
        selected = selected[-tail:]
    completed = []
    for owner in selected:
        source = runtime.by_order[owner]
        seed, edit = source['seed'], source['edit_id']
        target = weights / f'{owner}_P4.pt'
        if target.exists():
            checkpoint = load_state(target)
            if (checkpoint['edit'], checkpoint['seed'], checkpoint['steps'], checkpoint['lock']) != (
                    edit, seed, 160, layout['manifest_digest']):
                raise ValueError('Saved checkpoint has a different training binding')
        else:
            before = time.time()
            initial = runtime.checkpoint('MED', owner)
            runtime.seed(seed)
            expert = runtime.expert(owner, initial)
            state, trace = train(runtime, expert, initial, events, schedules[owner], BETA,
                                 joint=True, reset_writer=False)
            if (not all(torch.isfinite(v).all() for v in state.values())
                    or all(torch.equal(v, initial[k]) for k, v in state.items())):
                raise ValueError('Invalid trained state')
            temporary = target.with_suffix(f'.{os.getpid()}.tmp')
            write_state(temporary, dict(state=state, edit=edit, seed=seed, steps=len(trace),
                                        lock=layout['manifest_digest'], beta=BETA,
                                        seconds=time.time()-before, trace=trace))
            # A completed canonical checkpoint wins even if both lanes reach
            # the same edit after a prolonged interruption.
            try:
                os.link(temporary,target)
            except FileExistsError:
                saved = load_state(target)
                if any(not torch.equal(val,saved['state'][k]) for k,val in state.items()):
                    raise ValueError('Parallel trajectories differ')
            finally:
                temporary.unlink()
        completed.append(owner)
        print('PROGRESS', len(completed), len(selected), flush=True)
    assert not runtime.generations and versions == [p._version for p in runtime.model.parameters()]
    json_write('complete.json', dict(owners=len(completed), updates=160*len(completed), beta=BETA,
                                     seconds=time.time()-started, peak=torch.cuda.max_memory_reserved()))


if __name__ == '__main__':
    main()
