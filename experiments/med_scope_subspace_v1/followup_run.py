"""Launch the dependency-ordered full-bank evaluation or common-cohort L2."""
import json
import os
from pathlib import Path
import shutil
import signal
import time

from .run_s0 import record, run_group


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
