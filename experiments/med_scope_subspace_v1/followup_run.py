"""Launch the dependency-ordered full-bank evaluation or common-cohort L2."""
import json
import os
from pathlib import Path
import shutil
import signal
import statistics
import time

from .run_s0 import record, run_group


def help_training(setup):
    import torch

    training = Path(setup['training'])
    weights = training/'weights'
    clock = json.loads((training/'launch.json').read_text())
    parts = list(weights.glob('*_P4.pt'))
    remaining = 112-len(parts)
    resource = clock['deadline']-time.time()-900
    if remaining<=0 or len(parts)<3 or resource<=0:
        return
    per_edit = statistics.median(torch.load(p,map_location='cpu',weights_only=True)['seconds'] for p in parts)
    tail = max(0, remaining-int(resource/(1.05*per_edit)))
    if not tail:
        return
    if tail>=remaining or tail*per_edit>=resource:
        raise TimeoutError('Remaining F work cannot fit on GPU 7 within the original clock')
    root = Path.cwd()
    with (root/'allocation.json').open('x') as out:
        json.dump(dict(gpu7_training_tail=tail,training_done=len(parts),seconds_per_edit=per_edit,
                       original_deadline=clock['deadline']),out)
    folder = root/'r'
    folder.mkdir()
    os.chdir(folder)
    layout=json.loads((training/'layout.json').read_text())
    record('layout.json',dict(layout,tail=tail,shared_weights=str(weights)))
    config=json.loads((training/'config.json').read_text())
    record('config.json',config)
    try:
        run_group('work',[[]],[7],clock['deadline'],500_000_000,
                  entrypoint='experiments.med_scope_subspace_v1.train_fullbank')
    finally:
        os.chdir(root)


def main():
    setup = json.loads(Path('queue.json').read_text())
    kind = setup['stage']
    if kind=='fe':
        prerequisite = Path(setup['prerequisite'])
        while not prerequisite.is_file():
            if time.time()>=setup['queue_end']:
                raise TimeoutError('Full-bank training did not finish before its registered limit')
            parent_log = prerequisite.with_name('log')
            if parent_log.exists() and 'Traceback' in parent_log.read_text():
                raise RuntimeError('Full-bank training failed')
            time.sleep(60)
        assert json.loads(prerequisite.read_text())['owners']==112
    elif not Path('g0_delivered.json').is_file():
        raise ValueError('L2 is queued behind G0 delivery')
    elif setup.get('training'):
        try:
            help_training(setup)
        except (RuntimeError,TimeoutError) as error:
            record('allocation_failure.json',dict(error=str(error)))
    started = time.time()
    deadline = started+setup['run_seconds']
    def expired(_number, _frame):
        raise TimeoutError('Follow-up deadline')
    signal.signal(signal.SIGALRM,expired)
    signal.alarm(setup['run_seconds']-30)
    record('started.json',dict(started=started,deadline=deadline))
    contract = dict(outputs=str(Path.cwd().parent),p_weights=setup['pilot_weights'],
        deadline=deadline-60,memory_bytes=56_623_104_000,max_forwards=70000,max_generations=10000)
    if kind=='fe':
        record('config.json',contract)
        run_group('work',[['eval']],[6],deadline,setup['storage_cap'],
                  entrypoint='experiments.med_scope_subspace_v1.fullbank_eval')
    else:
        panel = Path('panel.json')
        from hashlib import sha256
        digest = sha256(panel.read_bytes()).hexdigest()
        assert digest==setup['roster_digest']
        parent = Path.cwd()
        for name, checkpoint in setup['models'].items():
            subfolder=parent/name
            subfolder.mkdir()
            os.chdir(subfolder)
            shutil.copyfile(parent/panel,'panel.json')
            record('protocol.json',dict(lanes=1,digest=digest,limit_bytes=[contract['memory_bytes']],deadline=deadline))
            record('config.json',contract)
            os.environ['Q_LANE']='0'
            if checkpoint:
                os.environ['QWEN_MODEL_CHECK']=checkpoint
                entry='experiments.med_mdu_v2_admission_v1.qwen_mechanism'
            else:
                entry='experiments.med_scope_subspace_v1.lingshu_l2'
            run_group('work',[['measure']],[7],deadline,setup['storage_cap']//3,entrypoint=entry)
            os.chdir(parent)
        record('complete.json',dict(arms=len(setup['models']),editors=116,ended=time.time()))


if __name__=='__main__':
    main()
